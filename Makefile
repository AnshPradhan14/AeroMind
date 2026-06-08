.PHONY: install train test run docker-build docker-run

install:
	pip install -r requirements.txt

train:
	python scratch_train_models.py

test:
	pytest tests/ --cov

run:
	streamlit run Home.py

docker-build:
	docker build -t aeromind .

docker-run:
	docker run -p 8501:8501 --env-file .env aeromind
