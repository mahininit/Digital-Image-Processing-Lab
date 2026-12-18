import cv2
import matplotlib.pyplot as plt

# 1. Read the image
image = cv2.imread("image1.jpeg")
if image is None:
    raise FileNotFoundError("image1.jpeg not found")

# 2. Display the original image (BGR -> RGB for Matplotlib)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.figure()
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")
plt.show()

# 3. Print dimensions & 4. Pixel value at (100, 100)
print("Image shape (H, W, C):", image.shape)
print("BGR pixel at (100, 100):", image[100, 100])

# 5. Convert to grayscale & 6. Print dimensions
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print("Grayscale shape (H, W):", gray.shape)

# 7. Display grayscale image
plt.figure()
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")
plt.show()

# 8. Resize to 300x300
resized_300 = cv2.resize(image_rgb, (300, 300))
plt.figure()
plt.imshow(resized_300)
plt.title("Resized (300x300)")
plt.axis("off")
plt.show()

# 9. Crop a portion of the image
crop = image_rgb[100:400, 100:400]
plt.figure()
plt.imshow(crop)
plt.title("Cropped Region")
plt.axis("off")
plt.show()

# 10. Save grayscale image as gray_output.jpg
cv2.imwrite("gray_output.jpg", gray)
cv2.imwrite("resized_300x300.jpg", cv2.cvtColor(resized_300, cv2.COLOR_RGB2BGR))
cv2.imwrite("crop_output.jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))