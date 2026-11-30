import backend

try:
    backend.analyze_file("sample.txt")

except Exception as error:
    print("Error type:", type(error).__name__)
    print("Error message:", error)
