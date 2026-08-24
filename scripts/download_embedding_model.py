from sentence_transformers import SentenceTransformer

from lky_chatbot.config import config


def main():
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    model.save(str(config.embedding_model_path))


if __name__ == "__main__":
    main()
