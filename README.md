<div id="top" align="center">

<p align="center">
  <h2 align="center">AGENTS-LLM: <u>A</u>ugmentative <u>GEN</u>eration of Challenging <u>T</u>raffic <u>S</u>cenarios with an Agentic <u>LLM</u> Framework
</h1>
  <h3 align="center"><a href="https://arxiv.org/pdf/2507.13729">Paper</a></h3>
</p>
<img src="assets/method_overview.png" width="600">
</div>

<br/>

> [**AGENTS-LLM: Augmentative GENeration of Challenging Traffic Scenarios with an Agentic LLM Framework**](https://arxiv.org/pdf/2507.13729)
>
> Yu Yao<sup>5†\* </sup>, Salil Bhatnagar<sup>2†\*</sup>, Markus Mazzola<sup>1</sup>, Vasileios Belagiannis<sup>2</sup>, [Igor Gilitschenski](https://www.gilitschenski.org/igor/)<sup>3,6</sup>, Luigi Palmieri<sup>1</sup>, Simon Razniewski<sup>4</sup>, and [Marcel Hallgarten](https://mh0797.github.io/)<sup>1</sup><br>
>
> <sup>1</sup>Robert Bosch GmbH, <sup>2</sup>Friedrich-Alexander-Universität Erlangen-Nürnberg \
> <sup>3</sup>University of Toronto <sup>4</sup>ScaDS.AI & TU Dresden, <sup>5</sup>Motional <sup>6</sup>Vector Institute
> 
> <sup>*</sup>denotes equal contribution, <sup>†</sup>work done while with Robert Bosch GmbH
>
>  International Conference on Intelligent Robots and Systems (IROS), 2025
<br/>

## 🚀 Highlights

**AGENTS-LLM** introduces a novel framework for augmenting real-world traffic scenarios with safety-critical edge cases using *agentic large language models (LLMs)*.  
It enables scalable, controllable, and cost-efficient scenario generation while preserving the realism of recorded driving data.

---

### 🚗 Core Contributions

- **Augmentative Scenario Generation with LLM Agents**  
  Rather than synthesizing scenes from scratch, AGENTS-LLM modifies existing real traffic scenarios through natural language instructions. This preserves realism while injecting rare and challenging corner cases.

- **Agentic LLM Architecture for Fine-Grained Control**  
  A structured, agent-based LLM workflow decomposes reasoning and editing steps, enabling precise, interpretable, and controllable scenario modifications — even with cost-efficient foundation models.

- **Real-Data Anchored Augmentation**  
  All generated scenarios are grounded in recorded driving data, minimizing distribution shift and maintaining physical plausibility.

- **Low-Cost, High-Quality Outputs**  
  The agentic design achieves high-quality augmentations without requiring large or expensive LLM deployments, enabling scalable usage.

- **Human Expert Validation**  
  Extensive expert evaluations demonstrate strong alignment between generated augmentations and intended modifications, matching the quality of manual expert-designed scenarios.

---

### 🤖 Why It Matters

- **Scalable Edge-Case Generation**  
  Dramatically reduces manual effort required to create rare, safety-critical traffic scenarios.

- **Improved Planner Stress Testing**  
  Enables more effective evaluation of autonomous driving planners by introducing controlled, challenging variations of real-world scenes.

- **Bridging Real and Synthetic Data**  
  Combines the realism of recorded datasets with the flexibility of generative methods — without fully synthetic artifacts.

- **Natural Language as an Interface**  
  Makes scenario editing accessible through intuitive text instructions, lowering the barrier for scenario design and experimentation.

## Changelog <a name="changelog"></a>
- **`[2026/02/25]`** initial release
  - scenario modification
  - visualization scripts

## Purpose of the project

This software is a research prototype, solely developed for and published as part of the [Agents-LLM](https://arxiv.org/abs/2507.13729) publication. It will neither be maintained nor monitored in any way.

## Installation

The agents-llm package requires _nuplan-devkit_ and _interPlan_.

After cloning this repository, download the _nuplan-devkit_ and _interPlan_ repositories and place them in the parent folder of this repository.

### nuplan devkit

```
cd nuplan-devkit
conda env create -f environment.yml
pip install -e .
```

### interplan

```
cd ../interplan-plugin
pip install -e .
```

### agents_llm

```
cd ../agents_llm
pip install -r requirements.txt
pip install -e .
```

### Setting environment variables

Open the file `.env` in the _agents_llm_ directory and adapt the environment variables to your own setup.

## Known issues

### nuplan-devkit

Problem: Installation of nuplan-devkit is stuck at `Installing pip dependencies: ...working... `

Solution: update the pip version in the `environment.yml` file in the nuplan-devkit folder to `pip=23.3.2`

## License and citation
AGENTS-LLM is open-sourced under the AGPL-3.0 license. See the [LICENSE](LICENSE) file for details.
```
@inproceedings{yao2025agents,
  author={Yao, Yu and Bhatnagar, Salil and Mazzola, Markus and Belagiannis, Vasileios and Gilitschenski, Igor and Palmieri, Luigi and Razniewski, Simon and Hallgarten, Marcel},
  booktitle={IROS}, 
  title={{AGENTS-LLM: Augmentative GENeration of Challenging Traffic Scenarios with an Agentic LLM Framework}}, 
  year={2025}
} 
```

## Other resources <a name="otherresources"></a>

-  [nuPlan-devkit](https://github.com/motional/nuplan-devkit/) | [tuPlan garage](https://github.com/autonomousvision/tuplan_garage) | [interPlan-devkit](https://github.com/mh0797/interPlan) 
- [Survey on Prediction and Planning](https://arxiv.org/pdf/2308.05731) | [interPlan](https://arxiv.org/pdf/2404.07569)
<p align="right">(<a href="#top">back to top</a>)</p>