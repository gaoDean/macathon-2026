import coremltools as ct

# Load the model
try:
    print("Loading model...")
    model = ct.models.MLModel('/Users/deangao/UNSYNC/U_PROJECTS/macathon-2026/pepperonipizza/pepperonipizza/YOLOE/yoloe-26s-seg.mlpackage')
    
    spec = model.get_spec()
    print("Model Inputs:")
    for inp in spec.description.input:
        print(f"Name: {inp.name}")
        print(inp.type)
        
    print("\nPreprocessing:")
    if spec.WhichOneof('Type') == 'neuralNetwork':
        print(spec.neuralNetwork.preprocessing)
    else:
        print("Not a standard neural network (likely ML Program).")

except Exception as e:
    print(f"Error: {e}")


