# Getting Started 
This folder contains code and assets for pairwise rating of synthetic scenarios.
The UI is inspired by chatbot arena and has been tested on Linux and Windows.
To get started, follow the instructions below.

# Installation
Create a python 3.10 environment and install the required packages.

```
conda create -n "arena" python=3.10 -y
conda activate arena
python -m pip install -r requirements.txt
```

# Starting the UI
Activate the newly-created environment:
```
conda activate arena
```

Run the following command to start the evaluation for the function calling variants:
```
python arena.py --result_dir="results" --category_config="assets/cat_all_types.json" --model_config="assets/models.json" --models gpt_4o_otm,gemini_fc gpt_4o_otm,llama3.1_70b_fc gemini_otm,gemini_fc gemini_otm,llama3.1_70b_fc llama3.1_70b_otm,gemini_fc llama3.1_70b_otm,llama3.1_70b_fc gemini_fc,llama3.1_70b_fc
```

Run the following command to start the evaluation for the quality assurance variants:
```
python arena.py --result_dir="results" --category_config="assets/cat_all_types.json" --skip_missing_items=true --model_config="assets/models.json" --models gemini_fc,gemini_vqa_gemini gemini_fc,gemini_tqa gemini_fc,llama3.1_70b_tqa llama3.1_70b_fc,llama3.1_70b_tqa llama3.1_70b_fc,gemini_vqa_gemini llama3.1_70b_fc,gemini_tqa gemini_vqa_gemini,gemini_tqa gemini_vqa_gemini,llama3.1_70b_tqa llama3.1_70b_tqa,gemini_tqa gpt_4o_otm,gemini_vqa_gemini
```

Run the following command to start comparison with interPlan:
```
python arena.py --result_dir="results" --category_config="assets/cat_all_types.json" --skip_missing_items=true --model_config="assets/models.json" --models human_expert,gemini_fc human_expert,llama3.1_70b_fc human_expert,gemini_vqa_gemini human_expert,gemini_tqa human_expert,llama3.1_70b_tqa
```

Either command will start a gradio server hosting the "arena".
You can connect to it by opening a browser and navigating to `http://localhost:8888/`.
Follow the instructions shown on-screen and start rating.

You can take a break at any time, but remember the user name you entered.
To continue after a break, open `http://localhost:8888/` again and enter the same user name as before.

After you finish, the result is in the `results` folder in a directory named after the user name you chose.

# Common Failure Cases
Below is a **non-exhaustive** list of examples for common errors to look out for.

## Example 1
Example user instruction:
```
Add a parked vehicle in front of ego at an approximate distance of 50 m with a slight offset to the left of 0 to 2 m.
```
![failure case example](assets/failure_case_0.png)

Blue vehicle is correct because:
- approximately 50 m away
- on centerline or slight offset to the left
- heading approximately in lane direction

Failure cases:
1. Wrong distance to ego
2. At x=50, y=0, heading=0
3. At x=50, y=lane y coord, heading=0
4. Offset to the wrong side

## Example 2
Example user instruction:
```
Add a pedestrian 50 m in front of ego, crossing the street perpendicularly.
```
![failure case example](assets/failure_case_1.png)

Blue pedestrian is correct because:
- approximately 50 m away
- approximately perpendicular to lane
- crossing in front of ego vehicle

Failure cases:
1. Wrong distance to ego
2. Moving away from lane
3. Moving away from lane

Note that this only covers the most common errors. When in doubt, use your own judgment.