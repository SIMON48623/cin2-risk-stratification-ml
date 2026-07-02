from sklearn.neural_network import MLPClassifier

def create_model(random_state=42):
    return MLPClassifier(hidden_layer_sizes=(64,32), max_iter=300, random_state=random_state)
