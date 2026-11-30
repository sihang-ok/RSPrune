import argparse

from PIL import Image

from rsprune import RSPrune, RSPruneConfig


def main():
    parser = argparse.ArgumentParser(description="Answer one image question with RSPrune")
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--prompt", help="Optional formatted generation prompt with choices")
    args = parser.parse_args()
    model = RSPrune(args.model, config=RSPruneConfig())
    with Image.open(args.image) as image:
        result = model.answer(image.convert("RGB"), args.question, prompt=args.prompt)
    print(result.answer)
    print(f"{result.retained_tokens}/{result.original_image_tokens} image tokens")


if __name__ == "__main__":
    main()
