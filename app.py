from flask import Flask, render_template, jsonify
import torch
import torch.nn as nn
import io
import base64
from PIL import Image

app = Flask(__name__)

# --- 1. DEFINE GENERATOR (Same as before) ---
class Generator(nn.Module):
    def __init__(self, z_dim=100, channels=3):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, channels, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, x):
        return self.net(x)

# --- 2. LOAD MODEL ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Generator().to(device)
try:
    model.load_state_dict(torch.load('generator_model.pth', map_location=device))
    model.eval()
    print("✅ Model loaded successfully!")
except:
    print("❌ Error: generator_model.pth not found.")

# --- 3. THE WEBSITE ROUTES ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate_face():
    # Generate Noise
    noise = torch.randn(1, 100, 1, 1, device=device)
    
    # Run Model
    with torch.no_grad():
        fake_img = model(noise).detach().cpu()

    # Process Image (Smooth it out)
    img_array = (fake_img[0].permute(1, 2, 0).numpy() + 1) / 2
    img_uint8 = (img_array * 255).astype('uint8')
    pil_img = Image.fromarray(img_uint8).resize((256, 256), Image.Resampling.LANCZOS)

    # Convert to Base64 (To send to HTML)
    img_io = io.BytesIO()
    pil_img.save(img_io, 'PNG')
    img_io.seek(0)
    img_base64 = base64.b64encode(img_io.getvalue()).decode('utf-8')

    return jsonify({'image': img_base64})

if __name__ == '__main__':
    app.run(debug=True)