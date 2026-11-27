import os

from dotenv import load_dotenv

# Basically load all the environment variables defined in .env file
load_dotenv()


def main():
    print("Hello from langchain-course!")
    print(os.environ.get("OLLAMA_HOST"))


if __name__ == "__main__":
    main()
