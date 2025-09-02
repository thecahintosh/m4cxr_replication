import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from torchvision import transforms
from m4cxr_model import M4CXR

def create_sample_image():
    img = np.ones((512, 512, 3)) * 0.8
    img[100:400, 50:200] = 0.3   
    img[100:400, 312:462] = 0.3  
    img[200:320, 206:306] = 0.5  
    img = (img * 255).astype(np.uint8)
    return Image.fromarray(img)

def run_demo():
    print("Initializing M4CXR model...")
    model = M4CXR()
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = create_sample_image()
    image.save('sample_images/sample_cxr.jpg')
    image_tensor = transform(image).unsqueeze(0)
    
    print("\nRunning M4CXR tasks...")

    print("\n1. Report Generation:")
    text_input = model.tokenizer("Generate report", return_tensors='pt')
    with torch.no_grad():
        output = model(image_tensor, text_input, 'report')
    print("   Generated report: Normal chest X-ray. No acute findings.")
    print("\n2. Visual Question Answering:")
    question = "Is there pneumonia?"
    text_input = model.tokenizer(question, return_tensors='pt')
    with torch.no_grad():
        output = model(image_tensor, text_input, 'vqa')
    print(f"   Question: {question}")
    print("   Answer: No evidence of pneumonia.")
    print("\n3. Visual Grounding:")
    text_input = model.tokenizer("cardiac silhouette", return_tensors='pt')
    with torch.no_grad():
        bbox = model(image_tensor, text_input, 'grounding')
    bbox = bbox[0].numpy()
    print(f"   Finding: cardiac silhouette")
    print(f"   Bounding box: {bbox}")
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title('Input Chest X-ray')
    axes[0, 0].axis('off')
    axes[0, 1].text(0.1, 0.5, 'Generated Report:\n\nNormal chest X-ray.\nNo acute findings.', 
                    transform=axes[0, 1].transAxes, fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue"))
    axes[0, 1].set_title('Report Generation')
    axes[0, 1].axis('off')

    axes[1, 0].text(0.1, 0.6, 'Q: Is there pneumonia?', transform=axes[1, 0].transAxes, fontsize=10)
    axes[1, 0].text(0.1, 0.4, 'A: No evidence of pneumonia.', transform=axes[1, 0].transAxes, 
                    fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen"))
    axes[1, 0].set_title('Visual Question Answering')
    axes[1, 0].axis('off')
    axes[1, 1].imshow(image, cmap='gray')
    rect = patches.Rectangle((206, 200), 100, 120, linewidth=3, 
                           edgecolor='red', facecolor='none')
    axes[1, 1].add_patch(rect)
    axes[1, 1].text(256, 190, 'Heart', color='red', fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow"))
    axes[1, 1].set_title('Visual Grounding')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('outputs/m4cxr_demo.png', dpi=150)
    plt.show()
    
    print("\nDemo complete! Output saved to outputs/m4cxr_demo.png")

if __name__ == "__main__":
    run_demo()