import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np

st.set_page_config(
    page_title="Pokémon Classifier",
    page_icon="⚡",
    layout="centered",
)

BUNDLE_PATH = "pokemon_mobilenetv2_bundle.pth"

VAL_TRANSFORMS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_model():
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    idx_to_class = bundle["idx_to_class"]
    num_classes = len(idx_to_class)

    net = models.mobilenet_v2(weights=None)
    in_features = net.classifier[1].in_features
    import torch.nn as nn
    net.classifier[1] = nn.Linear(in_features, num_classes)
    net.load_state_dict(bundle["model_state"])
    net.eval()
    return net, idx_to_class


def predict(image: Image.Image, model, idx_to_class, topk: int = 5):
    tensor = VAL_TRANSFORMS(image).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
    vals, idxs = probs.topk(topk)
    return [(idx_to_class[i.item()], round(v.item() * 100, 2)) for i, v in zip(idxs, vals)]


# ── UI ────────────────────────────────────────────────────────────────────────

st.title("⚡ Pokémon Classifier")
st.write(
    "Uploadez une image d'un Pokémon de la génération 1. "
    "Le modèle (MobileNetV2, accuracy top-1 **93.4 %**) vous dira de qui il s'agit."
)

uploaded_file = st.file_uploader(
    "Choisir une image", type=["jpg", "jpeg", "png"],
    help="Formats acceptés : JPG, JPEG, PNG"
)

model, idx_to_class = load_model()

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("Impossible de lire ce fichier. Assurez-vous d'envoyer une image JPG ou PNG valide.")
        st.stop()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Image uploadée", use_container_width=True)

    with col2:
        with st.spinner("Analyse en cours…"):
            results = predict(image, model, idx_to_class, topk=5)

        top_name, top_conf = results[0]
        st.success(f"**{top_name}** — {top_conf:.1f} % de confiance")

        st.markdown("#### Top 5 prédictions")
        for name, conf in results:
            st.progress(int(conf), text=f"{name} ({conf:.1f} %)")
else:
    st.info("Aucune image sélectionnée. Uploadez une image pour lancer la classification.")
