# AgentTutor

A multi-turn interactive intelligent education system that empowers personalized learning through LLM-powered generative multi-agent architecture.

## Abstract

The rapid advancement of large-scale language models (LLMs) has shown their potential to transform intelligent education systems (IESs) through automated teaching and learning support applications. However, current IESs often rely on single-turn static question-answering, which fails to assess learners' cognitive levels, cannot adjust teaching strategies based on real-time feedback, and is limited to providing simple one-off responses. 

To address these issues, we introduce **AgentTutor**, a multi-turn interactive intelligent education system to empower personalized learning. It features an LLM-powered generative multi-agent system and a learner-specific personalized learning profile environment that dynamically optimizes and delivers teaching strategies based on learners' learning status, personalized goals, learning preferences, and multimodal study materials.

## Key Modules

AgentTutor includes five key modules and learner profile environment:

- **Curriculum Decomposition**: Breaks down complex topics into manageable learning objectives
- **Learner Assessment**: Evaluates student understanding and cognitive levels in real-time
- **Dynamic Strategy**: Adapts teaching approaches based on student performance and preferences
- **Teaching Reflection**: Analyzes teaching effectiveness and optimizes strategies
- **Knowledge & Experience Memory**: Maintains comprehensive learning profiles and knowledge bases
-  **Learner Profile Environment**: A dynamic environment that simulates personalized learning scenarios

## Research Paper

For detailed methodology, experimental results, and theoretical foundations, please refer to the supplementary materials in the `supplementary_materials_agentTutor.pdf`.

## Model Training

The system includes a pre-trained dpo model in the `model/` directory. This model is trained using the methodology described in [TutorBot-DPO](https://github.com/umass-ml4ed/tutorbot-dpo).

The model training follows these steps:

1. SFT: Initial fine-tuning on tutor-student dialogue data
2. Distillation: Knowledge distillation from larger models
3. DPO Training: Direct preference optimization using human feedback

## Features

- **Intelligent Teaching**: AI-powered question generation and assessment
- **Adaptive Learning**: Dynamic difficulty adjustment based on student performance
- **Multimodal Support**: Process text, images, and PDF documents
- **Interactive Dialogue**: Real-time conversation with students
- **Knowledge Base**: RAG-enhanced learning with vector storage
- **Personalized Profiles**: Track student progress and preferences

## Architecture

```
src/
├── core/
│   ├── teacher/          # Teaching agents and strategies
│   ├── student/          # Student modeling and responses
│   └── knowledge/        # Knowledge base and processing
├── llm/                 # LLM interfaces and implementations
├── interfaces/          # API definitions
└── utils/               # Configuration and utilities
```

## Installation

1. Create a conda environment:
```bash
conda create -n agenttutor python=3.12
conda activate agenttutor
```

2. Clone the repository:
```bash
cd agentTutor
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

## Configuration

The system supports multiple LLM providers:

- **OpenAI**: GPT models via API
- **VLLM**: Local model
- **Multimodal**: Vision-language models

Configure in `src/utils/config/agent_config.yaml`:

```yaml
teaching_strategy:
  model: "gpt-3.5-turbo"
  api_key: "your-api-key"
  base_url: "your-base-url"

multimodal:
  model: "Qwen/Qwen2.5-VL-7B-Instruct"
  api_key: "your-api-key"
  base_url: "your-base-url"
```

## Examples

- `examples/basic_usage.py` - Basic teaching workflow
- `examples/comprehensive_teaching_demo.py` - Advanced features demonstration

Quick start:
```bash
python examples/basic_usage.py
python examples/comprehensive_teaching_demo.py
```

## License

This project is licensed under the Academic Research License - see the [LICENSE](LICENSE) file for details.