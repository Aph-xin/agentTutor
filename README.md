# AgentTutor

一个基于LLM的智能教学系统，支持个性化教学和自适应学习。

## 项目结构

```
agentTutor/
├── src/
│   ├── core/
│   │   ├── teacher/      # 教师模块
│   │   ├── student/      # 学生模块
│   │   └── knowledge/    # 知识库模块
│   ├── llm/             # LLM接口和实现
│   ├── interfaces/      # 接口定义
│   └── utils/           # 工具函数和配置
├── tests/               # 单元测试
├── examples/            # 示例代码
└── docs/               # 文档
```

## 功能特点

- 基于LLM的智能教学
- 个性化学习路径
- 自适应难度调整
- 知识库管理
- 学习进度跟踪

📋 最终保留的Demo功能定位
basic_usage.py → 入门学习
teaching_workflow.py → 标准教学流程
interactive_teaching_demo.py → 交互式教学
personalized_teaching_demo.py → 高级个性化功能
knowledge_base_usage.py → 知识库管理

## 安装

1. 克隆仓库：
```bash
git clone https://github.com/yourusername/agentTutor.git
cd agentTutor
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 设置环境变量：
   ```bash
cp .env.example .env
# 编辑.env文件，添加你的API密钥和其他配置
```

## 使用方法

1. 初始化知识库：
```python
from src.core.knowledge.knowledge_base import KnowledgeBase
from src.utils.config.config import VectorStoreConfig

config = VectorStoreConfig(
    persist_directory="./data/chroma_db",
    collection_name="rag-chroma"
)

kb = KnowledgeBase(
    txt_file="knowledge_base.txt",
    vector_store_config=config
)
kb.load_documents()
```

2. 创建教师实例：
```python
from src.core.teacher.teacher import Teacher
from src.utils.config.config import TeachingConfig

teaching_config = TeachingConfig(
    level="memory",
    score=0.2,
    question_type="normal"
)

teacher = Teacher(
    llm=llm,
    teaching_config=teaching_config
)
```

3. 创建学生实例：
```python
from src.core.student.student import Student

student = Student(
    llm=llm,
    api_key="your-api-key",
    base_url="your-base-url",
    vector_store_config=config,
    teaching_config=teaching_config
)
```

4. 运行教学流程：
   ```python
# 生成问题
question = teacher.generate_question(
    sub_objectives=sub_objectives,
    level="memory",
    score=0.2,
    task="Write a function",
    question_type="normal"
)

# 学生回答问题
answer = student.answer_directly(question)

# 评估答案
evaluation = teacher.evaluate_level(
    sub_objectives=sub_objectives,
    question=question,
    student_answer=answer,
    improved_level="memory",
    improved_score=0.3,
    previous_level="memory",
    previous_score=0.2
)
```

## 测试

运行所有测试：
```bash
python -m pytest tests/
```

运行特定测试：
   ```bash
python -m pytest tests/core/teacher/test_teacher.py
   ```

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License