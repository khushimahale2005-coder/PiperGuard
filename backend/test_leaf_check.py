
from transformers import pipeline
from PIL import Image

print("Loading image classifier...")

classifier = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224"
)

image_path = input("Enter the full path of an image: ").strip().strip('"')

image = Image.open(image_path).convert("RGB")

results = classifier(image)

print("\nTop predictions:")
for item in results[:5]:
    print(f"{item['label']}: {item['score']:.2%}")
