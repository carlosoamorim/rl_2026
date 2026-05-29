# Reinforcement Learning Project

## Overview
Welcome to your Reinforcement Learning (RL) course project. You will work in groups of 4 to 5 students. The project deadline is **5 June**. After submission, each group will present and defend their project. The format and structure of the presentation are up to each group.

## Introduction
Sepsis is one of the leading causes of death in intensive care units worldwide, accounting for millions of fatalities each year. It is a life-threatening condition triggered by the body's response to infection, and treatment requires continuous, high-stakes decisions:

- How much vasopressor medication to administer to stabilize blood pressure
- How much intravenous fluid to give to maintain circulation

These interventions must be balanced carefully: too little and the patient deteriorates; too much and treatment itself causes harm.

Traditionally, clinicians make these decisions using experience and clinical guidelines. However, the problem complexity (hundreds of patient states, dozens of possible actions, delayed outcomes, and high individual variability) makes it a natural RL use case.

In this project, you will develop and evaluate RL agents on the **ICU-Sepsis-v2** benchmark, built from the real MIMIC-III database. Each episode simulates one ICU patient trajectory.

- At each step, the agent observes patient state and selects a vasopressor + IV fluid action
- Episode ends in survival (reward +1) or death (reward 0)
- Objective: maximize survival while minimizing unnecessary treatment intensity

The project is structured into two configurations of the same environment to study the transition from tabular RL to deep RL.

## Configurations
### 1. Configuration A: Discrete State Space
The agent observes a discrete integer state (0-715).

- 716 states
- 25 actions
- Q-table size: 17,900 entries

Tabular methods are feasible. Full MDP model is available (transition probabilities and reward matrix), enabling model-based approaches such as Policy Iteration.

### 2. Configuration B: Continuous Observation Space
The agent observes a 47-dimensional continuous feature vector using normalized physiological measurements from Komorowski et al. (2018), including SOFA score, heart rate, lactate, blood pressure, creatinine, and other clinical variables.

Because observations are continuous, exact states are rarely repeated, tabular methods are no longer applicable, and function approximation with neural networks becomes necessary.

## Project Requirements
### 1. Algorithms
- Implement **two different RL algorithms** in each configuration (examples: DP, Monte Carlo, Q-Learning, SARSA, DDPG, PPO)
- You may use algorithms seen in class or explore new ones

### 2. Evaluation and Analysis
- Train agents and record metrics such as:
  - Total reward per episode / return
  - Convergence speed
  - Exploration vs exploitation balance
- Provide visualizations of learning progress (reward curves, success rates)
- Perform comparative analysis between algorithms and environments
- Justify all methodological choices in the report

### 3. Creative Extension
Design and implement an extension that goes beyond Config A and Config B. It may involve reward design, algorithms, environment settings, interpretability, or another meaningful direction.

In the report, justify:
- Motivation
- Expected outcome
- Actual outcome
- What it adds to understanding of the problem

## Project Objectives
- Choose suitable RL algorithms for different observation/action spaces and justify choices
- Explain exploration-exploitation trade-offs in a real-world setting
- Analyze learning through meaningful metrics and visualizations
- Interpret agent behavior in clinical context
- Understand limits of tabular methods and when deep RL is necessary

## Deliverables
### 1. Code Implementation
A Jupyter notebook (or one notebook per configuration) that reproduces reported results end-to-end without errors, uses fixed evaluation functions, and includes clear setup instructions.

### 2. Project Report (max 15 pages, excluding references and annexes)
- Introduction: clinical problem, why RL fits, overall approach
- Methodology: algorithms, rationale, key hyperparameters
- Evaluation: training curves, results table, convergence analysis, algorithm comparisons, and Config A vs Config B comparison
- Visualizations: meaningful plots for learning and performance
- Conclusion: findings, limitations, and possible improvements

## Evaluation Criteria
- Algorithm choice and justification (25%)
- Evaluation and comparative analysis (30%)
- Visualizations and interpretability (15%)
- Creative extension (10%)
- Code quality and reproducibility (10%)
- Presentation and report quality (10%)

## Submission Guidelines
Submit a compressed folder in Moodle containing:

- Group members listed clearly
- All code files and dependencies
- A well-structured PDF report
- Any additional notes or documentation
