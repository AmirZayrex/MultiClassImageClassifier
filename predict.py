import argparse
from src.predictor import get_predictor
from src.preprocessing.encoder import create_class_mapping
from src.data.loader import load_data_paths

def main():
    parser =  argparse.ArgumentParser(description='Predict image class')

    parser.add_argument( '--image_path',
                         '-i', required=True, type=str, help='path to input image')

    parser.add_argument( '--top_k', '-k',
                         type=int, default=3, help='number of top prediction classes to show')

    parser.add_argument( '--model', '-m',
                         default='artifacts/best_model.keras', type=str,)


    args = parser.parse_args()

    print("Loading class mapping")
    _, labels = load_data_paths("data/Dataset")
    _, idx_to_class = create_class_mapping(labels)


