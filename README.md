# LLM-daily-learning

> 凡学之不勤，必其志之尚未笃也。

记录我在大语言模型（Large Language Models, LLM）领域的日常学习：从 NLP 与 Transformer 基础出发，逐步整理模型架构、训练数据、微调、分布式训练、强化学习、推理优化与智能体相关知识。

仓库以中文 PDF 学习资料为主，辅以 Markdown 笔记和复习题目，适合按主题查阅，也方便沿着学习路线逐步复习。内容会随着学习持续补充和修订。

## 内容导航

| 模块 | 已整理内容 |
| --- | --- |
| [大模型模型基础](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80) | NLP、分词与词向量、语言模型、深度学习及基础题目 |
| [大模型基础架构](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80%E6%9E%B6%E6%9E%84) | Transformer、BERT、MoE、注意力机制、位置编码与解码策略 |
| [训练数据集](./%E8%AE%AD%E7%BB%83%E6%95%B0%E6%8D%AE%E9%9B%86) | 训练数据格式 |
| [有监督微调](./%E6%9C%89%E7%9B%91%E7%9D%A3%E5%BE%AE%E8%B0%83) | SFT 基础、Prompting、Adapter、LoRA 及预训练与微调题目 |
| [大模型微调方法](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BE%AE%E8%B0%83%E6%96%B9%E6%B3%95) | LoRA 系列方法、LLaMA-Factory 与 LlamaIndex 使用资料 |
| [分布式训练](./%E5%88%86%E5%B8%83%E5%BC%8F%E8%AE%AD%E7%BB%83) | 数据、张量、流水线、序列与 MoE 并行，混合并行及 DeepSpeed |
| [强化学习](./%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0) | 策略梯度（Policy Gradient） |
| [推理](./%E6%8E%A8%E7%90%86) | 推理优化、vLLM、TensorRT-LLM、TGI 与 FasterTransformer |
| [智能体](./%E6%99%BA%E8%83%BD%E4%BD%93) | MCP（Model Context Protocol） |

## 推荐学习路线

1. **打好基础**：从「大模型模型基础」入手，了解分词、词向量、语言模型与深度学习。
2. **理解架构**：学习 Transformer 的 Attention、归一化、位置编码与激活函数，再阅读 BERT、Llama、ChatGLM 和 MoE 相关资料。
3. **学习训练与微调**：结合训练数据格式，阅读有监督微调理论、LoRA 系列方法和 LLaMA-Factory 使用资料。
4. **理解训练扩展**：学习各类并行策略、DeepSpeed 与显存问题，梳理分布式训练的基本思路。
5. **拓展推理与应用**：阅读推理优化和推理框架资料，并按兴趣学习策略梯度与 MCP。

可以结合各目录中的题目和总结，检查理解并记录尚未解决的问题。

## 重点资料索引

### 模型基础与架构

- [语言模型](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80/%E8%AF%AD%E8%A8%80%E6%A8%A1%E5%9E%8B.pdf)
- [Transformer 核心组件](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80%E6%9E%B6%E6%9E%84/Transformer%E6%A8%A1%E5%9E%8B)
- [BERT 与结构细节](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80%E6%9E%B6%E6%9E%84/BERT)
- [MoE 论文与阅读笔记](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80%E6%9E%B6%E6%9E%84/MoE)
- [常见大模型：Llama 与 ChatGLM](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80%E6%9E%B6%E6%9E%84/%E5%B8%B8%E8%A7%81%E5%A4%A7%E6%A8%A1%E5%9E%8B)
- [MHA / MQA / GQA](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80%E6%9E%B6%E6%9E%84/%E6%B3%A8%E6%84%8F%E5%8A%9B/MHA_MQA_GQA.pdf)
- [解码策略：Top-k、Top-p 与 Temperature](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80%E6%9E%B6%E6%9E%84/%E8%A7%A3%E7%A0%81%E9%83%A8%E5%88%86/%E8%A7%A3%E7%A0%81%E7%AD%96%E7%95%A5%EF%BC%88Top-k%20%26%20Top-p%20%26%20Temperature%EF%BC%89.pdf)

### 训练与微调

- [训练数据格式](./%E8%AE%AD%E7%BB%83%E6%95%B0%E6%8D%AE%E9%9B%86/%E6%95%B0%E6%8D%AE%E6%A0%BC%E5%BC%8F.pdf)
- [有监督微调理论](./%E6%9C%89%E7%9B%91%E7%9D%A3%E5%BE%AE%E8%B0%83/%E7%90%86%E8%AE%BA)
- [预训练与微调复习题](./%E6%9C%89%E7%9B%91%E7%9D%A3%E5%BE%AE%E8%B0%83/%E9%A2%98%E7%9B%AE)
- [LoRA 系列微调方法](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BE%AE%E8%B0%83%E6%96%B9%E6%B3%95/LoRA%E7%B3%BB%E5%88%97%E5%BE%AE%E8%B0%83%E6%96%B9%E6%B3%95.md)
- [LLaMA-Factory 使用方法](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BE%AE%E8%B0%83%E6%96%B9%E6%B3%95/Llama-factory%E4%BD%BF%E7%94%A8%E6%96%B9%E6%B3%95.pdf)
- [LlamaIndex](./%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BE%AE%E8%B0%83%E6%96%B9%E6%B3%95/LlamaIndex.pdf)

### 分布式训练与强化学习

- [并行策略基础](./%E5%88%86%E5%B8%83%E5%BC%8F%E8%AE%AD%E7%BB%83/%E5%9F%BA%E7%A1%80%E7%9F%A5%E8%AF%86)
- [DeepSpeed 介绍](./%E5%88%86%E5%B8%83%E5%BC%8F%E8%AE%AD%E7%BB%83/DeepSpeed/deepspeed%E4%BB%8B%E7%BB%8D.pdf)
- [显存问题与分布式训练复习题](./%E5%88%86%E5%B8%83%E5%BC%8F%E8%AE%AD%E7%BB%83/%E6%80%BB%E7%BB%93%E7%AF%87)
- [策略梯度（PG）](./%E5%BC%BA%E5%8C%96%E5%AD%A6%E4%B9%A0/%E7%AD%96%E7%95%A5%E6%A2%AF%E5%BA%A6%EF%BC%88pg%EF%BC%89.pdf)

### 推理与智能体

- [推理优化技术](./%E6%8E%A8%E7%90%86/%E6%8E%A8%E7%90%86%E4%BC%98%E5%8C%96%E6%8A%80%E6%9C%AF)
- [推理框架资料](./%E6%8E%A8%E7%90%86/%E6%8E%A8%E7%90%86%E6%A1%86%E6%9E%B6)
- [MCP](./%E6%99%BA%E8%83%BD%E4%BD%93/MCP.pdf)

## 如何使用

- **在线阅读**：点击导航或资料链接，在 GitHub 中查看 Markdown 和 PDF；PDF 预览较慢时可下载后阅读。
- **按主题复习**：优先阅读对应目录下的基础资料，再结合总结与题目查漏补缺。
- **建立自己的笔记**：记录关键概念、公式、方法对比与实践中遇到的问题，逐步把资料整理成自己的知识体系。

## 后续计划

- [ ] 持续补充现有模块的 Markdown 笔记与知识点总结。
- [ ] 整理 Prompt 工程，包括 Zero-shot、Few-shot 与 Chain-of-Thought。
- [ ] 补充本地部署、量化与推理加速的实践记录。
- [ ] 整理可复现的微调与部署案例，记录环境、步骤和结果。
- [ ] 完善资料来源、参考链接及各模块之间的关联。

## 交流与贡献

欢迎通过 [Issues](https://github.com/liuweizz/LLM-daily-learning/issues) 讨论知识点、反馈错误或提出建议，也欢迎提交 Pull Request 补充笔记与学习资料。

提交资料时，请说明所属主题与来源；涉及实践内容时，尽量补充运行环境和复现步骤。

> 哪怕真理无穷，追求的脚步也不会停止。

—— [WeiZhong_Liu](https://github.com/liuweizz)
