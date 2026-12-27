#!/usr/bin/env python3
"""
Script d'exportation du générateur de triplan TripoSR vers ONNX.
Télécharge le modèle pré-entraîné depuis Hugging Face (stabilityai/TripoSR)
et extrait les modules image_tokenizer, tokenizer, backbone (DiT) et post_processor.
"""

import argparse
import contextlib
import gc
import math
import os
import sys
import traceback
import warnings

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

from tsr.system import TSR


class TriplaneGenerator(nn.Module):
    """
    Sous-ensemble du modèle TSR dédié à la synthèse du triplan 3D
    à partir d'un tenseur d'image normalisé [B, 3, H, W].
    """

    def __init__(self, tsr_model: TSR):
        super().__init__()
        self.image_tokenizer = tsr_model.image_tokenizer
        self.tokenizer = tsr_model.tokenizer
        self.backbone = tsr_model.backbone
        self.post_processor = tsr_model.post_processor

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # image: [B, 3, H, W] au format float32 normalisé ImageNet
        batch_size = image.shape[0]

        # L'encodeur DINOv2 attend la dimension Nv (nombre de vues = 1) : [B, 1, 3, H, W]
        rgb_cond = image.unsqueeze(1)
        input_image_tokens = self.image_tokenizer(rgb_cond)

        # Réorganisation [B, Nv, C, Nt] -> [B, Nv * Nt, C] compatible ONNX
        b, nv, c, nt = input_image_tokens.shape
        input_image_tokens = input_image_tokens.permute(0, 1, 3, 2).reshape(b, nv * nt, c)

        tokens = self.tokenizer(batch_size)
        tokens = self.backbone(tokens, encoder_hidden_states=input_image_tokens)
        detokenized = self.tokenizer.detokenize(tokens)
        scene_codes = self.post_processor(detokenized)

        return scene_codes


def patch_vit_interpolation():
    """
    Corrige l'interpolation bicubique des encodages de position de ViT pour ONNX.
    Évite la transmission de tenseurs dynamiques dans scale_factor qui fait
    échouer upsample_bicubic2d() lors du traçage.
    """
    try:
        from transformers.models.vit import modeling_vit

        def _patched_interpolate_pos_encoding(
            self, embeddings: torch.Tensor, height: int, width: int
        ) -> torch.Tensor:
            num_patches = embeddings.shape[1] - 1
            num_positions = self.position_embeddings.shape[1] - 1
            if num_patches == num_positions and height == width:
                return self.position_embeddings
            class_pos_embed = self.position_embeddings[:, :1]
            patch_pos_embed = self.position_embeddings[:, 1:]
            dim = embeddings.shape[-1]

            patch_size = getattr(self, "patch_size", None)
            if patch_size is None and hasattr(self, "patch_embeddings"):
                patch_size = getattr(self.patch_embeddings, "patch_size", None)

            if isinstance(patch_size, (tuple, list, torch.Size)):
                patch_h, patch_w = int(patch_size[0]), int(patch_size[1])
            elif isinstance(patch_size, int):
                patch_h, patch_w = patch_size, patch_size
            else:
                patch_h = patch_w = 16

            target_h = int(height) // patch_h
            target_w = int(width) // patch_w
            sqrt_num_pos = int(math.sqrt(num_positions))
            patch_pos_embed = patch_pos_embed.reshape(1, sqrt_num_pos, sqrt_num_pos, dim)
            patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)
            patch_pos_embed = nn.functional.interpolate(
                patch_pos_embed,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            )
            patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
            return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

        modeling_vit.ViTEmbeddings.interpolate_pos_encoding = _patched_interpolate_pos_encoding
    except ImportError:
        pass


def parse_args():
    parser = argparse.ArgumentParser(description="Exportation du triplan TripoSR vers ONNX")
    parser.add_argument(
        "--repo-id",
        type=str,
        default="stabilityai/TripoSR",
        help="Identifiant du dépôt Hugging Face (défaut : stabilityai/TripoSR)",
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default="config.yaml",
        help="Nom du fichier de configuration YAML",
    )
    parser.add_argument(
        "--weight-name",
        type=str,
        default="model.ckpt",
        help="Nom du fichier de poids (.ckpt ou .safetensors)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/triposr_triplane.onnx",
        help="Chemin de sortie du modèle ONNX",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="Version de l'opset ONNX (défaut : 17)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Périphérique utilisé pour l'export (défaut : cpu, recommandé pour éviter l'OOM VRAM pendant le traçage)",
    )
    parser.add_argument(
        "--constant-folding",
        action="store_true",
        default=False,
        help="Active le pliage de constantes (déconseillé, provoque MemoryError sur ce modèle)",
    )
    parser.add_argument(
        "--no-constant-folding",
        action="store_true",
        help="Désactive le pliage de constantes (comportement par défaut)",
    )
    parser.add_argument(
        "--fixed-batch",
        action="store_true",
        help="Fixe la taille de lot à 1 sans axes dynamiques pour fiabiliser le traçage ONNX",
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Ignore la vérification ONNX Runtime pour économiser la mémoire",
    )
    parser.add_argument(
        "--decoder-only",
        action="store_true",
        help="Exporte uniquement les poids du décodeur NeRF vers safetensors sans exporter l'ONNX",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    patch_vit_interpolation()

    device = torch.device(args.device)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Chargement du modèle TSR depuis '{args.repo_id}'...")
    tsr_model = TSR.from_pretrained(
        args.repo_id,
        config_name=args.config_name,
        weight_name=args.weight_name,
    )
    tsr_model.eval()
    tsr_model.to(device)

    # Libération du renderer non utilisé dans le triplan pour libérer de la mémoire
    if hasattr(tsr_model, "renderer"):
        del tsr_model.renderer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Sauvegarde des poids du décodeur NeRF pour le moteur Candle / Rust
    decoder_safetensors_path = output_path.parent / "triposr_decoder.safetensors"
    print(f"Exportation des poids du décodeur NeRF vers '{decoder_safetensors_path}'...")
    try:
        from safetensors.torch import save_file
        decoder_dict = {}
        for k, v in tsr_model.decoder.state_dict().items():
            decoder_dict[f"decoder.{k}"] = v.cpu().contiguous()
        num_tensors = len(decoder_dict)
        save_file(decoder_dict, str(decoder_safetensors_path))
        del decoder_dict
        print(f"Poids du décodeur NeRF ({num_tensors} tenseurs) sauvegardés avec succès dans {decoder_safetensors_path}.")
    except ImportError:
        print("Avertissement : le paquet 'safetensors' est absent. Installez-le avec 'pip install safetensors'.")
    except Exception as e:
        print(f"Avertissement : impossible d'exporter les poids safetensors du décodeur : {e}")

    if args.decoder_only:
        print("Exportation du décodeur terminée (--decoder-only activé). Arrêt du script.")
        return

    # Libération du décodeur devenu inutile dans le générateur ONNX
    if hasattr(tsr_model, "decoder"):
        del tsr_model.decoder

    generator = TriplaneGenerator(tsr_model).to(device)
    generator.eval()

    image_size = tsr_model.cfg.cond_image_size
    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32, device=device)

    # Libération du conteneur TSR racine pour préserver l'espace d'adressage mémoire
    del tsr_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"Génération du tenseur témoin avec l'entrée [1, 3, {image_size}, {image_size}]...")
    with torch.no_grad():
        ref_output = generator(dummy_input)

    print(f"Forme du triplan produit : {list(ref_output.shape)} ({ref_output.numel()} valeurs)")
    ref_np = ref_output.detach().cpu().numpy()
    del ref_output
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"Exportation ONNX vers '{output_path}' (opset {args.opset})...")
    dynamic_axes = None
    if not args.fixed_batch:
        dynamic_axes = {
            "image": {0: "batch_size"},
            "triplane": {0: "batch_size"},
        }

    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel") and hasattr(torch.nn.attention, "SDPBackend"):
        sdp_ctx = torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
    elif hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "sdp_kernel"):
        sdp_ctx = torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_mem_efficient=False,
            enable_math=True,
        )
    else:
        sdp_ctx = contextlib.nullcontext()

    with warnings.catch_warnings(), torch.no_grad(), sdp_ctx:
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        try:
            torch.onnx.export(
                generator,
                dummy_input,
                str(output_path),
                export_params=True,
                opset_version=args.opset,
                do_constant_folding=args.constant_folding,
                input_names=["image"],
                output_names=["triplane"],
                dynamic_axes=dynamic_axes,
            )
        except torch.OutOfMemoryError:
            print("Avertissement : mémoire GPU insuffisante pour tracer l'attention DiT. Bascule automatique sur CPU...")
            del generator, dummy_input
            gc.collect()
            torch.cuda.empty_cache()
            cpu_device = torch.device("cpu")
            generator = TriplaneGenerator(tsr_model).to(cpu_device).eval()
            dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32, device=cpu_device)
            torch.onnx.export(
                generator,
                dummy_input,
                str(output_path),
                export_params=True,
                opset_version=args.opset,
                do_constant_folding=args.constant_folding,
                input_names=["image"],
                output_names=["triplane"],
                dynamic_axes=dynamic_axes,
            )

    # Libération immédiate des modèles PyTorch avant toute validation ONNX
    dummy_input_np = dummy_input.detach().cpu().numpy()
    del generator, dummy_input
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not args.skip_validation:
        print("Vérification de la validité du graphe ONNX...")
        try:
            import onnx

            onnx_model = onnx.load(str(output_path))
            onnx.checker.check_model(onnx_model)
            print("Structure ONNX validée avec succès.")
        except ImportError:
            print("Avertissement : le paquet 'onnx' n'est pas installé, vérification formelle omise.")

        print("Validation numérique via ONNX Runtime...")
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
            ort_inputs = {"image": dummy_input_np}
            ort_outputs = session.run(None, ort_inputs)
            ort_triplane = ort_outputs[0]

            max_diff = np.max(np.abs(ref_np - ort_triplane))
            mean_diff = np.mean(np.abs(ref_np - ort_triplane))
            print(f"Écart maximal absolu PyTorch vs ONNX Runtime : {max_diff:.6e}")
            print(f"Écart moyen absolu (MAE) : {mean_diff:.6e}")
            if max_diff < 5e-3:
                print("Inférence validée : les résultats correspondent au niveau de précision float32 attendu.")
            else:
                print("Attention : écart supérieur au seuil standard de tolérance.")
        except ImportError:
            print("Avertissement : 'onnxruntime' non installé dans l'environnement Python.")
    else:
        print("Validation ONNX Runtime omise (--skip-validation activé).")

    print(f"\nModèle ONNX disponible pour le moteur Rust : {output_path.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("Échec lors de l'exportation ONNX :", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)