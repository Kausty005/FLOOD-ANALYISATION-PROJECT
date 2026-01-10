# processing/depth_model.py
import torch
import cv2
import numpy as np

class MiDaSWrapper:
    def __init__(self, model_type="MiDaS_small", device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        self.model_type = model_type

        # load model via torch.hub (will download on first run)
        # valid model_type: "MiDaS_small", "DPT_Large", "DPT_Hybrid", etc.
        print(f"Loading MiDaS model '{model_type}' on device {self.device} ...")
        self.model = torch.hub.load("intel-isl/MiDaS", model_type)
        self.model.to(self.device).eval()

        # transforms helper from the MiDaS hub repo
        self.transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if model_type == "MiDaS_small":
            self.transform = self.transforms.small_transform
        else:
            self.transform = self.transforms.default_transform

    def predict(self, bgr_image):
        """
        bgr_image: HxWx3 numpy array (OpenCV BGR)
        returns: depth_rel (HxW) numpy array normalized to 0..1
        """
        # convert to RGB for the MiDaS transform
        img = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        # Apply the MiDaS transform. Different transforms may return:
        # - a 3-D tensor (C,H,W) OR
        # - a 4-D tensor already batched (1,C,H,W)
        input_tensor = self.transform(img)

        # move to device and ensure correct shape: (N,C,H,W)
        if isinstance(input_tensor, torch.Tensor):
            # if unbatched (3 dims), add batch dim
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0).to(self.device)
            elif input_tensor.dim() == 4:
                input_tensor = input_tensor.to(self.device)
            else:
                raise RuntimeError(f"Unexpected tensor shape from transform: {input_tensor.shape}")
        else:
            # transform may sometimes return a numpy array; convert to tensor
            input_tensor = torch.from_numpy(np.asarray(input_tensor)).float().to(self.device)
            if input_tensor.dim() == 3:
                input_tensor = input_tensor.unsqueeze(0)

        # Run the model (disable grad)
        with torch.no_grad():
            prediction = self.model(input_tensor)

            # some MiDaS variants return shape (N, H, W) or (N,1,H,W). Normalize accordingly.
            # Ensure prediction is shape (N,1,H,W) before interpolation
            if prediction.dim() == 4:
                pred = prediction
            elif prediction.dim() == 3:
                # (N,H,W) -> (N,1,H,W)
                pred = prediction.unsqueeze(1)
            else:
                raise RuntimeError(f"Unexpected prediction shape from model: {prediction.shape}")

            # Resize prediction to original image size:
            # pred shape is (N,1,Hm,Wm). We take the first batch element.
            pred_resized = torch.nn.functional.interpolate(
                pred,
                size=img.shape[:2],  # (H, W)
                mode="bicubic",
                align_corners=False,
            ).squeeze().cpu().numpy()  # after squeeze -> (H, W) if batch=1

        # If squeeze returned (H,W) or (N,H,W) handle it:
        if pred_resized.ndim == 3:
            # (N,H,W) - take first element
            pred_resized = pred_resized[0]

        # Normalize to 0..1 for downstream processing (avoid divide by zero)
        minv = pred_resized.min()
        maxv = pred_resized.max()
        denom = (maxv - minv) if (maxv - minv) > 1e-6 else 1.0
        pred_norm = (pred_resized - minv) / denom

        return pred_norm