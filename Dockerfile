# Production container for RuleGuard KG (Loop A AI SDLC + Loop B Claims Guardrail)
FROM python:3.11-slim

WORKDIR /app

COPY policy_data.py kg_engine.py rules_dmn.json mcp_rules.py app.py test_suite.py scale_engine.py production_scale_sim.py ./
# Verify all 8 edge-case assertions at image build time (fail-fast CI/CD gate)
RUN python test_suite.py

EXPOSE 8000

CMD ["python", "-c", "import app; app.run_server(host='0.0.0.0', port=8000, open_browser=False)"]