import argparse
from PIL import Image
from models.taskflow import make_model
from torchvision import transforms
import os
import numpy as np
import torch
import cv2
from mmcv import Config

def get_parse():
    parser = argparse.ArgumentParser(description='Prediction using trained model')
    parser.add_argument('--config', default='configs/University-Release_config.py', type=str, help='config file path')
    parser.add_argument('--model_path', default='checkpoints/university_release_train/output/net_best.pth', type=str, help='trained model path')
    parser.add_argument('--uav_image', default='', type=str, help='UAV image path')
    parser.add_argument('--satellite_image', default='', type=str, help='Satellite image path')
    parser.add_argument('--output_dir', default='output/prediction', type=str, help='output directory')
    opt = parser.parse_args()
    return opt

def main():
    # Load configuration
    opt = get_parse()
    cfg = Config.fromfile(opt.config)
    
    # Update configuration with command line arguments
    cfg.merge_from_dict(vars(opt))
    
    # Create output directory
    if not os.path.exists(cfg.output_dir):
        os.makedirs(cfg.output_dir)
    
    # Load model
    print("Loading model...")
    model = make_model(cfg)
    state_dict = torch.load(cfg.model_path)
    model.load_state_dict(state_dict)
    model = model.cuda()
    model.eval()
    
    # Define transformations
    transform_uav = transforms.Compose([
        transforms.Resize(cfg.data_config["UAVhw"], interpolation=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    transform_satellite = transforms.Compose([
        transforms.Resize(cfg.data_config["Satellitehw"], interpolation=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load and preprocess images
    print("Loading and preprocessing images...")
    uav_image = Image.open(cfg.uav_image)
    satellite_image = Image.open(cfg.satellite_image)
    
    # Apply transformations
    z = transform_uav(uav_image).unsqueeze(0).cuda()
    x = transform_satellite(satellite_image).unsqueeze(0).cuda()
    
    # Make prediction
    print("Making prediction...")
    with torch.no_grad():
        response, _ = model(z, x)
        
        # Apply sigmoid if needed
        if cfg.model["loss"]["cls_loss"].get("use_softmax", False):
            response = torch.softmax(response, dim=1)[:, 1:]
        else:
            response = torch.sigmoid(response)
        
        # Apply hanning filter if configured
        if cfg.test_config["filterR"] > 1:
            kernel = np.outer(np.hanning(cfg.test_config["filterR"]), np.hanning(cfg.test_config["filterR"]))
            kernel = torch.from_numpy(kernel).float().cuda()
            response = torch.nn.functional.conv2d(response, kernel.unsqueeze(0).unsqueeze(0), padding=cfg.test_config["filterR"]//2)
        
        # Get response map
        map = response.squeeze().cpu().detach().numpy()
    
    # Find prediction position
    h, w = map.shape
    pred_y, pred_x = np.unravel_index(np.argmax(map), (h, w))
    
    # Convert to satellite image coordinates
    satellite_width, satellite_height = cfg.data_config["Satellitehw"]
    pred_x_img = int(pred_x / w * satellite_width)
    pred_y_img = int(pred_y / h * satellite_height)
    
    print(f"Prediction result:")
    print(f"- Response map shape: {map.shape}")
    print(f"- Max response value: {np.max(map):.4f}")
    print(f"- Predicted position in response map: ({pred_x}, {pred_y})")
    print(f"- Predicted position in satellite image: ({pred_x_img}, {pred_y_img})")
    
    # Visualize and save results
    print("Saving visualization...")
    
    # Resize satellite image to match the configured size
    satellite_image_resized = satellite_image.resize(cfg.data_config["Satellitehw"])
    satellite_image_cv = cv2.cvtColor(np.asarray(satellite_image_resized), cv2.COLOR_RGB2BGR)
    
    # Draw prediction circle
    satellite_image_cv = cv2.circle(satellite_image_cv, (pred_x_img, pred_y_img), 
                                  8, color=(255, 0, 0), thickness=3)
    
    # Save UAV image
    uav_image_cv = cv2.cvtColor(np.asarray(uav_image), cv2.COLOR_RGB2BGR)
    uav_save_path = os.path.join(cfg.output_dir, "uav_image.jpg")
    cv2.imwrite(uav_save_path, uav_image_cv)
    
    # Save satellite image with prediction
    satellite_save_path = os.path.join(cfg.output_dir, "satellite_image_prediction.jpg")
    cv2.imwrite(satellite_save_path, satellite_image_cv)
    
    # Save response map
    response_map_save_path = os.path.join(cfg.output_dir, "response_map.jpg")
    # Normalize response map for visualization
    map_normalized = (map - np.min(map)) / (np.max(map) - np.min(map)) * 255
    map_normalized = map_normalized.astype(np.uint8)
    map_color = cv2.applyColorMap(map_normalized, cv2.COLORMAP_JET)
    cv2.imwrite(response_map_save_path, map_color)
    
    print(f"Prediction completed!")
    print(f"Results saved in: {cfg.output_dir}")
    print(f"- UAV image: {uav_save_path}")
    print(f"- Satellite image with prediction: {satellite_save_path}")
    print(f"- Response map: {response_map_save_path}")

if __name__ == '__main__':
    main()