import io
import numpy as np
from PIL import Image, ImageOps
import cv2


def assess_image(image_bytes, filename=""):
    try:
        image = Image.open(io.BytesIO(image_bytes))
        detected_format = image.format
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        return {
            "valid": False,
            "image_status": "Invalid image",
            "quality_status": "Image needs improvement",
            "file_format_status": "Invalid or unsupported file",
            "file_format": "Unavailable",
            "file_size_status": "Unavailable",
            "file_size_bytes": len(image_bytes),
            "brightness_status": "Unavailable",
            "sharpness_status": "Unavailable",
            "resolution_status": "Unavailable",
            "instructions": "Upload a valid JPG, JPEG or PNG image.",
        }

    width, height = image.size
    file_size = len(image_bytes)
    allowed_formats = {"JPEG", "PNG"}
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    extension_format = {
        "jpg": "JPEG",
        "jpeg": "JPEG",
        "png": "PNG",
    }.get(extension)

    format_status = (
        "Valid" if detected_format in allowed_formats and extension_format == detected_format
        else "Unsupported or mismatched format"
    )
    if file_size > 10 * 1024 * 1024:
        size_status = "Too large"
    elif file_size == 0:
        size_status = "Empty file"
    else:
        size_status = "Within 10 MB limit"

    array = np.asarray(image)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    mean_brightness = float(gray.mean())
    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if mean_brightness < 55:
        brightness_status = "Too dark"
    elif mean_brightness > 205:
        brightness_status = "Too bright"
    else:
        brightness_status = "Good"

    if laplacian_variance < 80:
        sharpness_status = "Likely blurred"
    else:
        sharpness_status = "Sharp enough"

    if width < 128 or height < 128:
        resolution_status = "Too small"
    elif width * height < 256 * 256:
        resolution_status = "Low resolution"
    else:
        resolution_status = "Suitable resolution"

    problems = []
    if brightness_status != "Good":
        problems.append("retake in balanced lighting")
    if sharpness_status == "Likely blurred":
        problems.append("hold the camera steady and refocus")
    if resolution_status != "Suitable resolution":
        problems.append("upload a larger image")
    if format_status != "Valid":
        problems.append("upload a JPG, JPEG or PNG file")
    if size_status != "Within 10 MB limit":
        problems.append("upload a file no larger than 10 MB")

    good = not problems
    return {
        "valid": True,
        "file_format_status": format_status,
        "file_format": detected_format or "Unavailable",
        "file_size_status": size_status,
        "file_size_bytes": file_size,
        "image_status": "Good image" if good else "Image needs improvement",
        "quality_status": "Good" if good else "Needs improvement",
        "brightness_status": brightness_status,
        "brightness": mean_brightness,
        "sharpness_status": sharpness_status,
        "sharpness": laplacian_variance,
        "resolution_status": resolution_status,
        "width": width,
        "height": height,
        "instructions": "No retake needed." if good else "Please " + "; ".join(problems) + ".",
    }
