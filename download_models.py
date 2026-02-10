"""
Pre-download all required models to avoid timeout issues
Run this once before running fusion_x_main.py
"""

import os
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '300'

print("📥 Downloading models - this may take 5-10 minutes...")
print("This only needs to be done ONCE. Models will be cached.\n")

# Set cache directory (optional - defaults to ~/.cache/huggingface)
cache_dir = os.path.expanduser("~/.cache/huggingface")
print(f"📁 Cache directory: {cache_dir}\n")

try:
    print("1️⃣  Downloading CLIP model...")
    from transformers import CLIPModel, CLIPProcessor
    
    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32",
        cache_dir=cache_dir
    )
    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32",
        cache_dir=cache_dir
    )
    print("   ✅ CLIP downloaded successfully!\n")
    
    print("2️⃣  Downloading BERT model...")
    from transformers import AutoTokenizer, AutoModel
    
    tokenizer = AutoTokenizer.from_pretrained(
        "bert-base-uncased",
        cache_dir=cache_dir
    )
    bert_model = AutoModel.from_pretrained(
        "bert-base-uncased",
        cache_dir=cache_dir
    )
    print("   ✅ BERT downloaded successfully!\n")
    
    print("="*60)
    print("🎉 All models downloaded and cached!")
    print("="*60)
    print(f"📁 Models saved to: {cache_dir}")
    print("\nYou can now run fusion_x_main.py without internet issues.")
    print("Models will load from cache instantly! ⚡")
    
except Exception as e:
    print(f"\n❌ Error downloading models: {e}")
    print("\n💡 Troubleshooting tips:")
    print("   1. Check your internet connection")
    print("   2. Try using a VPN if HuggingFace is blocked")
    print("   3. Wait a few minutes and try again")
    print("   4. Use Solution 3 below (manual download)")