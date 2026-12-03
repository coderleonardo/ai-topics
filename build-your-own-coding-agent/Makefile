.PHONY: install template agent test

TEMPLATE_REPO := https://github.com/alexeygrigorev/django_template.git

install:  ## install the agent's dependencies
	uv sync

template:  ## clone Alexey Grigorev's Django template (not committed to this repo)
	@if [ -d django_template ]; then echo "django_template/ already exists"; \
	else git clone --depth 1 $(TEMPLATE_REPO) django_template && rm -rf django_template/.git; fi

agent:  ## start the coding agent in the terminal: make agent NAME=todo
	uv run python -m coding_agent.main $(NAME)

test:  ## offline tests (no API key needed)
	uv run pytest -q
