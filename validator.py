# validator.py
import sys
from pathlib import Path
import json
import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

# -------------------------------------------------
# Path fix for local imports
# -------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))

from model import EfficientNetCBAM
from gradcam import GradCAM, overlay_cam_on_image

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
IMAGE_PATH = "C:\\Users\\ASUS\\Downloads\\pepper bell bacterial spot.jpeg"
MODEL_PATH = "best_model.pth"
CLASS_NAMES_PATH = "class_names.json"
DISEASE_DB_PATH = "disease_db.json"

IMG_SIZE = 224
TOP_K = 3

CAM_THRESHOLD = 0.45        # infected region threshold
LOW_RISK = 20               # %
MEDIUM_RISK = 50            # %

OUTPUT_CAM = "gradcam_overlay.png"
OUTPUT_CONTOUR = "infected_contours.png"

# -------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------
# LOAD METADATA
# -------------------------------------------------
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

with open(DISEASE_DB_PATH, "r") as f:
    disease_db = json.load(f)

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
model = EfficientNetCBAM(num_classes=len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device).eval()

# -------------------------------------------------
# IMAGE TRANSFORM
# -------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------------------------------------------------
# LOAD IMAGE
# -------------------------------------------------
image = Image.open(IMAGE_PATH).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
with torch.no_grad():
    logits = model(input_tensor)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

top_indices = np.argsort(probs)[-TOP_K:][::-1]
main_idx = top_indices[0]
main_class = class_names[main_idx]
confidence = probs[main_idx] * 100

# -------------------------------------------------
# CLASS PARSING
# -------------------------------------------------
if "healthy" in main_class.lower():
    plant = main_class.split("_")[0]
    disease = "healthy"
    status = "HEALTHY"
else:
    plant, disease = main_class.split("_", 1)
    status = "DISEASE DETECTED"

# -------------------------------------------------
# TERMINAL REPORT (PREDICTION)
# -------------------------------------------------
print("\n" + "=" * 70)
print("🌿 PLANT DISEASE VALIDATION REPORT")
print("=" * 70)

print(f"📌 STATUS       : {status}")
print(f"🌱 PLANT        : {plant}")
print(f"🦠 DISEASE      : {disease}")
print(f"📊 CONFIDENCE   : {confidence:.2f}%")

print("\n🔝 TOP PREDICTIONS")
for idx in top_indices:
    print(f"   • {class_names[idx]} → {probs[idx]*100:.2f}%")

# -------------------------------------------------
# DISEASE INFO
# -------------------------------------------------
info = disease_db.get(plant, {}).get(disease, {})

print("\n💡 DISEASE INFORMATION")
for k, v in info.items():
    if k != "supplements":
        print(f"   {k.upper():<12}: {v}")

# -------------------------------------------------
# GRAD-CAM
# -------------------------------------------------
gradcam = GradCAM(model, device=device)

# FIX: unpack GradCAM output
cam, _ = gradcam.generate(input_tensor, class_idx=main_idx)

# Ensure cam is NumPy array
cam = np.array(cam)

# -------------------------------------------------
# INFECTED vs NON-INFECTED ANALYSIS
# -------------------------------------------------
infected_mask = cam >= CAM_THRESHOLD
infected_area = int(np.sum(infected_mask))
total_area = cam.size
risk_percent = (infected_area / total_area) * 100

# Determine risk level based on infection percentage
if risk_percent < LOW_RISK:
    risk_level = "LOW"
elif risk_percent < MEDIUM_RISK:
    risk_level = "MEDIUM"
else:
    risk_level = "HIGH"


# -------------------------------------------------
# VISUAL OUTPUTS
# -------------------------------------------------
# Grad-CAM overlay
overlay_img, cam_map = overlay_cam_on_image(image, cam)
overlay_img.save(OUTPUT_CAM)


# Contour visualization
orig_np = np.array(image.resize((IMG_SIZE, IMG_SIZE)))
mask_uint8 = (infected_mask * 255).astype(np.uint8)
contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contour_img = orig_np.copy()
cv2.drawContours(contour_img, contours, -1, (255, 0, 0), 2)

cv2.imwrite(OUTPUT_CONTOUR, cv2.cvtColor(contour_img, cv2.COLOR_RGB2BGR))

# -------------------------------------------------
# TERMINAL REPORT (GRAD-CAM)
# -------------------------------------------------
print("\n🔬 GRAD-CAM REGION ANALYSIS")
print(f"   ▸ Infected Area     : {infected_area} pixels")
print(f"   ▸ Non-Infected Area : {total_area - infected_area} pixels")

print("\n⚠️ RISK ASSESSMENT")
print(f"   ▸ Infection Spread  : {risk_percent:.2f}%")
print(f"   ▸ Risk Level        : {risk_level}")

print("\n📷 GENERATED OUTPUTS")
print(f"   ▸ {OUTPUT_CAM}        (heatmap overlay)")
print(f"   ▸ {OUTPUT_CONTOUR}    (infected region contours)")

print("\n🧠 INTERPRETATION")
if risk_level == "LOW":
    print("   Minor infection detected. Monitoring is advised.")
elif risk_level == "MEDIUM":
    print("   Moderate infection detected. Preventive treatment recommended.")
else:
    print("   Severe infection detected. Immediate intervention required.")

print("=" * 70)
print("✅ VALIDATION COMPLETE")
print("=" * 70)
