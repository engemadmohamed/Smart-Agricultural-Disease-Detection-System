import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
import sys
import warnings
warnings.filterwarnings('ignore')
def preprocess_leaf_image(image_path):
    """Load and preprocess leaf image"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (256, 256))
    return img_resized

def remove_background(img):
    """Remove background using color-based segmentation"""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    result = cv2.bitwise_and(img, img, mask=mask)
    return result, mask

def enhance_leaf_features(img):
    """Enhance leaf features for better disease detection"""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    enhanced_lab = cv2.merge([l, a, b])
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    return enhanced_rgb
# ═══════════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════
def extract_color_features(img):
    """Extract color-based features"""
    features = []
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    
    for channel in cv2.split(img):
        features.extend([np.mean(channel), np.std(channel)])
    
    for channel in cv2.split(hsv):
        features.extend([np.mean(channel), np.std(channel)])
    
    hist_r = cv2.calcHist([img], [0], None, [32], [0, 256])
    hist_g = cv2.calcHist([img], [1], None, [32], [0, 256])
    hist_b = cv2.calcHist([img], [2], None, [32], [0, 256])
    
    features.extend(hist_r.flatten().tolist()[:10])
    features.extend(hist_g.flatten().tolist()[:10])
    features.extend(hist_b.flatten().tolist()[:10])
    
    return np.array(features)

def extract_texture_features(img):
    """Extract texture features using LBP"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    def calculate_lbp(img, radius=1, n_points=8):
        lbp = np.zeros_like(img)
        for i in range(radius, img.shape[0] - radius):
            for j in range(radius, img.shape[1] - radius):
                center = img[i, j]
                code = 0
                for k in range(n_points):
                    angle = 2 * np.pi * k / n_points
                    x = i + int(radius * np.cos(angle))
                    y = j + int(radius * np.sin(angle))
                    if img[x, y] >= center:
                        code |= (1 << k)
                lbp[i, j] = code
        return lbp
    
    lbp = calculate_lbp(gray)
    hist, _ = np.histogram(lbp.flatten(), bins=32, range=(0, 256))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)
    features = hist.tolist()
    
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    features.append(edge_density)
    
    return np.array(features)

def extract_shape_features(mask):
    """Extract shape features from leaf mask"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return np.zeros(5)
    
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-6)
    
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / (h + 1e-6)
    rect_area = w * h
    extent = float(area) / (rect_area + 1e-6)
    
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = float(area) / (hull_area + 1e-6)
    
    return np.array([area, perimeter, circularity, aspect_ratio, solidity])

def extract_all_features(img, mask):
    """Extract all features from image"""
    color_features = extract_color_features(img)
    texture_features = extract_texture_features(img)
    shape_features = extract_shape_features(mask)
    all_features = np.concatenate([color_features, texture_features, shape_features])
    return all_features

# ═══════════════════════════════════════════════════════════════
# DISEASE DETECTION
# ═══════════════════════════════════════════════════════════════

def detect_disease_spots(img):
    """Detect disease spots on leaf"""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    
    lower_brown = np.array([10, 50, 20])
    upper_brown = np.array([20, 255, 200])
    brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
    
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 255, 50])
    dark_mask = cv2.inRange(hsv, lower_dark, upper_dark)
    
    disease_mask = cv2.bitwise_or(brown_mask, yellow_mask)
    disease_mask = cv2.bitwise_or(disease_mask, dark_mask)
    
    kernel = np.ones((3,3), np.uint8)
    disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN, kernel)
    disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_CLOSE, kernel)
    
    total_pixels = np.sum(img[:,:,1] > 0)
    disease_pixels = np.sum(disease_mask > 0)
    disease_percentage = (disease_pixels / (total_pixels + 1e-6)) * 100
    
    return disease_mask, disease_percentage

def assess_disease_severity(disease_percentage, features):
    """Assess disease severity"""
    if disease_percentage < 5:
        return "Healthy", 0
    elif disease_percentage < 15:
        return "Early Stage", 1
    elif disease_percentage < 30:
        return "Moderate", 2
    elif disease_percentage < 50:
        return "Severe", 3
    else:
        return "Critical", 4

# ═══════════════════════════════════════════════════════════════
# DISEASE CLASSIFIER
# ═══════════════════════════════════════════════════════════════

class DiseaseClassifier:
    """Plant disease classifier using Random Forest"""
    
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        self.disease_names = [
            "Healthy", "Bacterial Spot", "Early Blight", "Late Blight",
            "Leaf Mold", "Septoria Leaf Spot", "Spider Mites", "Target Spot",
            "Mosaic Virus", "Yellow Leaf Curl Virus"
        ]
        
        self.disease_info = {
            "Healthy": {
                "description": "Plant is healthy with no visible diseases",
                "symptoms": "Green, uniform leaf color without spots or discoloration",
                "treatment": "Continue regular care and monitoring"
            },
            "Bacterial Spot": {
                "description": "Caused by Xanthomonas bacteria",
                "symptoms": "Small brown spots with yellow halos, leaf yellowing",
                "treatment": "Remove infected leaves, apply copper-based bactericide, improve air circulation"
            },
            "Early Blight": {
                "description": "Fungal disease caused by Alternaria solani",
                "symptoms": "Brown spots with concentric rings (target pattern), lower leaves affected first",
                "treatment": "Remove infected leaves, apply fungicide, rotate crops, mulch soil"
            },
            "Late Blight": {
                "description": "Devastating fungal disease caused by Phytophthora infestans",
                "symptoms": "Large brown/black lesions, white fungal growth in humid conditions",
                "treatment": "Remove infected plants immediately, apply fungicide preventively, ensure good drainage"
            },
            "Leaf Mold": {
                "description": "Fungal disease common in high humidity",
                "symptoms": "Yellow patches on upper leaf surface, gray/brown mold underneath",
                "treatment": "Improve ventilation, reduce humidity, remove affected leaves, apply fungicide"
            },
            "Septoria Leaf Spot": {
                "description": "Fungal disease caused by Septoria lycopersici",
                "symptoms": "Small circular spots with dark borders and gray centers",
                "treatment": "Remove infected leaves, apply fungicide, avoid overhead watering, mulch soil"
            },
            "Spider Mites": {
                "description": "Tiny arachnid pests that feed on plant sap",
                "symptoms": "Yellow speckling, fine webbing, leaf bronzing and curling",
                "treatment": "Spray with water, apply insecticidal soap or neem oil, introduce predatory mites"
            },
            "Target Spot": {
                "description": "Fungal disease with characteristic target-like lesions",
                "symptoms": "Brown spots with concentric rings, similar to early blight",
                "treatment": "Remove infected tissue, apply fungicide, improve air circulation"
            },
            "Mosaic Virus": {
                "description": "Viral disease causing mottled leaf patterns",
                "symptoms": "Mottled light/dark green pattern, leaf distortion, stunted growth",
                "treatment": "Remove infected plants, control aphid vectors, use virus-free seeds"
            },
            "Yellow Leaf Curl Virus": {
                "description": "Viral disease transmitted by whiteflies",
                "symptoms": "Upward leaf curling, yellowing, stunted growth",
                "treatment": "Remove infected plants, control whitefly population, use resistant varieties"
            }
        }
    
    def predict(self, features):
        if not self.is_trained:
            return self._rule_based_prediction(features)
        prediction = self.model.predict([features])[0]
        probabilities = self.model.predict_proba([features])[0]
        confidence = np.max(probabilities) * 100
        return prediction, confidence
    
    def _rule_based_prediction(self, features):
        color_variance = features[1]
        texture_complexity = features[42]
        
        if color_variance < 30:
            return 0, 75.0
        elif color_variance < 50 and texture_complexity > 0.1:
            return 2, 65.0
        elif color_variance > 70:
            return 3, 60.0
        else:
            return 1, 55.0
    
    def get_disease_name(self, prediction):
        return self.disease_names[prediction]
    
    def get_disease_info(self, disease_name):
        return self.disease_info.get(disease_name, {})

# ═══════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════

def visualize_detection_results(original_img, processed_img, disease_mask,
                                disease_name, severity, disease_percentage, confidence):
    """Create comprehensive visualization"""
    fig = plt.figure(figsize=(12, 8), dpi=100)
    
    plt.subplot(2, 3, 1)
    plt.imshow(original_img)
    plt.title('Original Leaf Image', fontsize=9, fontweight='bold')
    plt.axis('off')
    
    plt.subplot(2, 3, 2)
    plt.imshow(processed_img)
    plt.title('Preprocessed (Background Removed)', fontsize=9, fontweight='bold')
    plt.axis('off')
    
    plt.subplot(2, 3, 3)
    disease_overlay = original_img.copy()
    disease_overlay[disease_mask > 0] = [255, 0, 0]
    plt.imshow(disease_overlay)
    plt.title('Disease Spots Detection', fontsize=9, fontweight='bold')
    plt.axis('off')
    
    plt.subplot(2, 3, 4)
    plt.imshow(disease_mask, cmap='hot')
    plt.title('Disease Mask (Hot Map)', fontsize=9, fontweight='bold')
    plt.axis('off')
    
    plt.subplot(2, 3, 5)
    categories = ['Healthy\nArea', 'Diseased\nArea']
    percentages = [100 - disease_percentage, disease_percentage]
    colors = ['#90EE90', '#FF6B6B']
    bars = plt.bar(categories, percentages, color=colors, edgecolor='black', linewidth=2)
    plt.ylabel('Percentage (%)', fontsize=11, fontweight='bold')
    plt.title('Leaf Health Analysis', fontsize=12, fontweight='bold')
    plt.ylim([0, 100])
    
    for bar, pct in zip(bars, percentages):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{pct:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.subplot(2, 3, 6)
    plt.axis('off')
    
    severity_colors = {
        "Healthy": "#00FF00", "Early Stage": "#FFFF00",
        "Moderate": "#FFA500", "Severe": "#FF4500", "Critical": "#FF0000"
    }
    
    result_text = f"""
DETECTION RESULTS 
Disease Detected:
➤ {disease_name}

Confidence Level:
➤ {confidence:.1f}%

Disease Severity:
➤ {severity}

Affected Area:
➤ {disease_percentage:.2f}%

Health Status:
"""
    if severity == "Healthy":
        result_text += "✓Plant is healthy!\n"
    elif severity == "Early Stage":
        result_text += "⚠Early detection - treat now\n"
    elif severity == "Moderate":
        result_text += " ⚠Requires immediate treatment\n"
    elif severity == "Severe":
        result_text += "✗Critical-urgent action needed\n"
    else:
        result_text += "✗CRITICAL-may not recover"
    
    plt.text(0.1, 0.5, result_text, fontsize=8.5, family='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round',
             facecolor=severity_colors[severity], alpha=0.3))
    
    plt.tight_layout(pad=3.0)
    plt.subplots_adjust(
    wspace=0.35,   # horizontal space between images
    hspace=0.35    # vertical space between images
)
    return fig

# MAIN PROCESSING
# ═══════════════════════════════════════════════════════════════

def process_leaf_image(image_path, classifier, verbose=True):
    """Main processing function"""
    if verbose:
        print(f"\nProcessing: {image_path}")
    
    original_img = preprocess_leaf_image(image_path)
    processed_img, mask = remove_background(original_img)
    enhanced_img = enhance_leaf_features(processed_img)
    disease_mask, disease_percentage = detect_disease_spots(enhanced_img)
    features = extract_all_features(enhanced_img, mask)
    prediction, confidence = classifier.predict(features)
    disease_name = classifier.get_disease_name(prediction)
    severity, severity_score = assess_disease_severity(disease_percentage, features)
    disease_info = classifier.get_disease_info(disease_name)
    
    if verbose:
        print(f"Disease: {disease_name} | Confidence: {confidence:.1f}% | Severity: {severity}")
    
    fig = visualize_detection_results(
        original_img, processed_img, disease_mask,
        disease_name, severity, disease_percentage, confidence
    )
    
    return {
        'disease_name': disease_name,
        'confidence': confidence,
        'severity': severity,
        'disease_percentage': disease_percentage,
        'disease_info': disease_info,
        'figure': fig,
        'original_img': original_img
    }
# GUI APPLICATION
# ═══════════════════════════════════════════════════════════════

class ModernPlantDiseaseDetectorGUI:
    """Enhanced Modern GUI Application"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("🌿 Smart Agricultural Disease Detection System")
        self.root.geometry("1600x950")
        self.root.configure(bg='#1a1a1a')
        
        self.classifier = DiseaseClassifier()
        self.current_image_path = None
        self.test_images = []
        
        self.load_test_images()
        self.setup_gui()
    
    def load_test_images(self):
        """Load available test images"""
        test_dir = "test_images"
        if os.path.exists(test_dir):
            self.test_images = sorted([
                os.path.join(test_dir, f) for f in os.listdir(test_dir)
                if f.endswith(('.jpg', '.png', '.jpeg'))
            ])
    
    def setup_gui(self):
        """Setup modern GUI components"""
        # Header
        header = tk.Frame(self.root, bg='#0d7377', height=100)
        header.pack(fill='x', padx=0, pady=0)
        
        title = tk.Label(header,
                        text="🌿 SMART AGRICULTURAL DISEASE DETECTION SYSTEM 🌿",
                        font=('Helvetica', 28, 'bold'),
                        bg='#0d7377', fg='white')
        title.pack(pady=30)
        
        # Main container
        main = tk.Frame(self.root, bg='#1a1a1a')
        main.pack(fill='both', expand=True, padx=15, pady=15)
        
        # Left panel - Controls
        left = tk.Frame(main, bg='#2d2d2d', width=380)
        left.pack(side='left', fill='y', padx=(0, 10))
        left.pack_propagate(False)
        
        # Control buttons section
        btn_frame = tk.Frame(left, bg='#2d2d2d')
        btn_frame.pack(pady=25, padx=20)
        
        # Upload button
        upload_btn = tk.Button(btn_frame,
                              text="📤 UPLOAD IMAGE",
                              command=self.upload_image,
                              font=('Helvetica', 14, 'bold'),
                              bg='#14a085', fg='white',
                              width=22, height=3,
                              cursor='hand2',
                              relief='flat',
                              activebackground='#0d7377')
        upload_btn.pack(pady=8)
        
        # Analyze button
        self.analyze_btn = tk.Button(btn_frame,
                                     text="🔬 ANALYZE DISEASE",
                                     command=self.analyze_disease,
                                     font=('Helvetica', 14, 'bold'),
                                     bg='#ff6b35', fg='white',
                                     width=22, height=2,
                                     cursor='hand2',
                                     relief='flat',
                                     state='disabled',
                                     activebackground='#e85a2e')
        self.analyze_btn.pack(pady=8)
        
        # Test images section
        test_frame = tk.LabelFrame(left,
                                  text="📁 Test Images Library",
                                  font=('Helvetica', 12, 'bold'),
                                  bg='#2d2d2d', fg='#14a085',
                                  relief='ridge', bd=2)
        test_frame.pack(pady=15, padx=20, fill='both', expand=True)
        
        # Scrollable test images
        canvas = tk.Canvas(test_frame, bg='#2d2d2d', highlightthickness=0)
        scrollbar = ttk.Scrollbar(test_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#2d2d2d')
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Add test image buttons
        if self.test_images:
            for idx, img_path in enumerate(self.test_images, 1):
                img_name = os.path.basename(img_path)
                btn = tk.Button(scrollable_frame,
                               text=f"{idx}. {img_name}",
                               command=lambda p=img_path: self.load_test_image(p),
                               font=('Courier', 10),
                               bg='#3d3d3d', fg='white',
                               width=35, height=2,
                               cursor='hand2',
                               relief='flat',
                               anchor='w',
                               padx=10)
                btn.pack(pady=3, padx=5, fill='x')
        else:
            lbl = tk.Label(scrollable_frame,
                          text="No test images found\nin 'test_images/' folder",
                          font=('Helvetica', 10),
                          bg='#2d2d2d', fg='#888888')
            lbl.pack(pady=20)
        
        canvas.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        scrollbar.pack(side="right", fill="y")
        
        # Results panel
        results_frame = tk.LabelFrame(left,
                                     text="📊 Detection Results",
                                     font=('Helvetica', 12, 'bold'),
                                     bg='#2d2d2d', fg='#14a085',
                                     relief='ridge', bd=2)
        results_frame.pack(pady=10, padx=20, fill='x')
        
        self.results_text = tk.Text(results_frame,
                                   height=8,
                                   font=('Courier', 9),
                                   bg='#1a1a1a', fg='#00ff00',
                                   wrap='word',
                                   relief='flat')
        self.results_text.pack(padx=10, pady=10, fill='x')
        
        # Right panel - Visualization
        right = tk.Frame(main, bg='#2d2d2d')
        right.pack(side='right', fill='both', expand=True)
        
        # Canvas for results
        self.canvas_frame = tk.Frame(right, bg='#1a1a1a')
        self.canvas_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Welcome message
        welcome = tk.Label(self.canvas_frame,
                          text="🌿 Welcome to Plant Disease Detection\n\n"
                               "Upload your leaf image or select from test images\n"
                               "to begin analysis",
                          font=('Helvetica', 18),
                          bg='#1a1a1a', fg='#14a085',
                          justify='center')
        welcome.place(relx=0.5, rely=0.5, anchor='center')
    
    def upload_image(self):
        """Upload custom image"""
        file_path = filedialog.askopenfilename(
            title="Select Leaf Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff *.gif")]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.analyze_btn.config(state='normal', bg='#ff6b35')
            self.results_text.delete('1.0', tk.END)
            self.results_text.insert('1.0',
                f"✓ Image loaded successfully!\n\n"
                f"File: {os.path.basename(file_path)}\n\n"
                f"Click 'ANALYZE DISEASE' to start detection...")
            
            self.show_image_preview(file_path)
    
    def load_test_image(self, image_path):
        """Load a test image"""
        self.current_image_path = image_path
        self.analyze_btn.config(state='normal', bg='#ff6b35')
        self.results_text.delete('1.0', tk.END)
        self.results_text.insert('1.0',
            f"✓ Test image selected!\n\n"
            f"File: {os.path.basename(image_path)}\n\n"
            f"Click 'ANALYZE DISEASE' to start detection...")
        
        self.show_image_preview(image_path)
    
    def show_image_preview(self, image_path):
        """Show image preview"""
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
        
        try:
            img = Image.open(image_path)
            img.thumbnail((800, 800))
            photo = ImageTk.PhotoImage(img)
            
            preview = tk.Label(self.canvas_frame, image=photo, bg='#1a1a1a')
            preview.image = photo
            preview.pack(expand=True)
            
            caption = tk.Label(self.canvas_frame,
                             text=f"Preview: {os.path.basename(image_path)}",
                             font=('Helvetica', 12),
                             bg='#1a1a1a', fg='#888888')
            caption.pack(pady=10)
        except Exception as e:
            messagebox.showerror("Error", f"Could not load image preview: {e}")
    
    def analyze_disease(self):
        """Analyze the loaded image"""
        if not self.current_image_path:
            return
        
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
        
        self.results_text.delete('1.0', tk.END)
        self.results_text.insert('1.0', "⏳ Analyzing... Please wait...")
        self.root.update()
        
        try:
            results = process_leaf_image(self.current_image_path, self.classifier, verbose=False)
            
            fig = results['figure']
            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill='both', expand=True)
            
            self.results_text.delete('1.0', tk.END)
            
            result_text = f"""
╔══════════════════════════════╗
║   ANALYSIS COMPLETE ✓        ║
╚══════════════════════════════╝

🦠 Disease: {results['disease_name']}
📊 Confidence: {results['confidence']:.1f}%
⚠️  Severity: {results['severity']}
📏 Affected: {results['disease_percentage']:.2f}%

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INFORMATION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{results['disease_info'].get('description', 'N/A')}

SYMPTOMS:
{results['disease_info'].get('symptoms', 'N/A')}

TREATMENT:
{results['disease_info'].get('treatment', 'N/A')}
""" 
            self.results_text.insert('1.0', result_text)
            
            messagebox.showinfo("Analysis Complete",
                              f"Disease detected: {results['disease_name']}\n"
                              f"Severity: {results['severity']}\n\n"
                              f"Check results panel for details!")
            
        except Exception as e:
            self.results_text.delete('1.0', tk.END)
            self.results_text.insert('1.0', f"❌ Error:\n{str(e)}")
            messagebox.showerror("Analysis Error",
                               f"An error occurred during analysis:\n{str(e)}")
# COMMAND LINE INTERFACE
# ═══════════════════════════════════════════════════════════════

def run_cli(image_path=None):
    """Run command line interface"""
    print("\n" + "="*70)
    print("🌿 Plant Disease Detection - Command Line Mode")
    print("="*70)
    
    classifier = DiseaseClassifier()
    
    if image_path is None:
        # Interactive mode
        print("\nNo image path provided.")
        print("\nOptions:")
        print("1. Provide image path now")
        print("2. Use test image")
        
        choice = input("\nEnter choice (1 or 2): ").strip()
        
        if choice == "2":
            test_dir = "test_images"
            if os.path.exists(test_dir):
                samples = sorted([f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.png'))])
                print(f"\nAvailable test images ({len(samples)}):")
                for i, sample in enumerate(samples, 1):
                    print(f"{i}. {sample}")
                
                sample_choice = input(f"\nChoose sample (1-{len(samples)}): ").strip()
                try:
                    idx = int(sample_choice) - 1
                    if 0 <= idx < len(samples):
                        image_path = os.path.join(test_dir, samples[idx])
                    else:
                        print("Invalid choice!")
                        return
                except:
                    print("Invalid input!")
                    return
            else:
                print("Test images not found!")
                return
        else:
            image_path = input("\nEnter image path: ").strip()
    
    if not os.path.exists(image_path):
        print(f"\nError: File not found: {image_path}")
        return
    
    # Process image
    print(f"\n{'='*70}")
    print(f"Analyzing: {os.path.basename(image_path)}")
    print(f"{'='*70}")
    
    try:
        results = process_leaf_image(image_path, classifier, verbose=True)
        
        print(f"\n{'='*70}")
        print("DETAILED RESULTS")
        print(f"{'='*70}")
        print(f"Disease: {results['disease_name']}")
        print(f"Confidence: {results['confidence']:.2f}%")
        print(f"Severity: {results['severity']}")
        print(f"Affected Area: {results['disease_percentage']:.2f}%")
        print(f"\nDescription: {results['disease_info'].get('description', 'N/A')}")
        print(f"Symptoms: {results['disease_info'].get('symptoms', 'N/A')}")
        print(f"Treatment: {results['disease_info'].get('treatment', 'N/A')}")
        print(f"{'='*70}\n")
        
        print("Displaying visualization...")
        plt.show()
        
        print("\n✓ Analysis complete!")
        
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()

# ═══════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    """Main entry point - decides between GUI and CLI"""
    
    # Check command line arguments
    if len(sys.argv) > 1 and sys.argv[1] == '--cli':
        # Command line mode
        image_path = sys.argv[2] if len(sys.argv) > 2 else None
        run_cli(image_path)
    else:
        # GUI mode (default)
        print("\n" + "="*70)
        print("🌿 SMART AGRICULTURAL DISEASE DETECTION SYSTEM 🌿")
        print("="*70)
        print("\nStarting GUI application...")
        print("\nTip: Use --cli flag for command line mode")
        print("     Example: python plant_disease_detector.py --cli image.jpg")
        print("\n" + "="*70 + "\n")
        
        root = tk.Tk()
        app = ModernPlantDiseaseDetectorGUI(root)
        
        print("✓ GUI Ready! You can now:")
        print("  • Upload your own leaf images")
        print("  • Select from test images")
        print("  • Get instant disease detection")
        print("\n" + "="*70 + "\n")
        
        root.mainloop()

if __name__ == "__main__":
    main()
