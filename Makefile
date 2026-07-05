install:
	pip install -r requirements.txt

build-index:
	python -m src.features.build_features
	python -m src.indexing.build_index

predict:
	python -m src.inference.predict --track "Blinding Lights" --n 10

test:
	pytest

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
