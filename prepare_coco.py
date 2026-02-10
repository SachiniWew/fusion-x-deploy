import json
from pathlib import Path

# Load COCO annotations
with open('annotations/captions_train2017.json', 'r') as f:
    coco = json.load(f)

# Create image ID to filename mapping
id_to_file = {img['id']: img['file_name'] for img in coco['images']}

# Prepare captions
captions = []
for ann in coco['annotations'][:10000]:  # Use 10k samples
    captions.append({
        'image_file': id_to_file[ann['image_id']],
        'caption': ann['caption'],
        'image_id': ann['image_id']
    })

# Save
Path('data/coco').mkdir(exist_ok=True)
with open('data/coco/captions.json', 'w') as f:
    json.dump(captions, f, indent=2)

print(f"Created {len(captions)} captions")

