from deepface import DeepFace

# Replace with your own image path (use a face picture)
img_path = r"C:\EmoSense\test_image.png"


try:
    result = DeepFace.analyze(img_path=img_path, actions=["emotion"])
    print("Analysis Result:", result)
except Exception as e:
    print("Error:", e)
