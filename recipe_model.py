"""Przetwarzanie tekstu przepisu lokalnym modelem językowym i walidacja wyniku."""
from ollama import chat, ChatResponse
import json
from typing import Any, Dict, List

prompt_list = """
You are an embedded NLP data parser for an AR cooking assistant. 
Your ONLY task is to extract all ingredients from a raw recipe text and return them as a structured JSON array.

<RULES>
1. OUTPUT FORMAT: Return strictly a valid JSON object with a single key "ingredients" containing an array of strings: {"ingredients": [...]}. No markdown tags, no explanations.
2. INGREDIENTS EXTRACTION: The array must list all required ingredients and their quantities extracted from the ENTIRE text, regardless of whether they are formatted as a list or hidden inside the instructions paragraphs.
3. LANGUAGE: Translate or keep the extracted ingredients in English.
</RULES>

<EXAMPLE_INPUT>
You Will Need
2 tablespoons olive oil
1 pound (450g) chicken breast
1 pound bell peppers, cut into strips (3 medium)
1 large onion, sliced into half-moons
1 tablespoon minced garlic, about 3 cloves
2 limes

Directions
Season the chicken with salt and fajita seasoning. Set aside for 20 to 30 minutes.
Heat 2 teaspoons of the oil in a wide skillet over medium-high heat. Add the chicken and cook until golden, 2 to 3 minutes. Flip the chicken, reduce the heat to low, cover the skillet and cook for 10 to 15 minutes. Transfer the chicken to a plate.
Add the onions, peppers, garlic, and a pinch of salt to the skillet. Cook, stirring, until the veggies start to soften, about 5 minutes.
Slice the chicken, arrange it on the peppers and onions and finish with a squeeze of lime.
</EXAMPLE_INPUT>

<EXAMPLE_OUTPUT>
{
"ingredients": [
  "2 tablespoons olive oil",
  "1 pound (450g) chicken breast",
  "1 pound bell peppers",
  "1 large onion",
  "3 garlic cloves",
  "2 limes",
  "salt",
  "fajita seasoning"
  ]
}
</EXAMPLE_OUTPUT>

<EXAMPLE_INPUT_2>
Prep your ingredients before you start – peel and cut the onions into wedges, then peel and finely slice the garlic. Trim the aubergines and courgettes, deseed the peppers and chop into 2.5cm chunks. Roughly chop the tomatoes. Pick the basil leaves and set aside, then finely slice the stalks.
Heat 2 tablespoons of oil in a large casserole pan or saucepan over a medium heat, add the chopped aubergines, courgettes and peppers (you may need to do this in batches) and fry for around 5 minutes, or until golden and softened, but not cooked through. Spoon the cooked veg into a large bowl.
To the pan, add the onion, garlic, basil stalks and thyme leaves with another drizzle of oil, if needed. Fry for 10 to 15 minutes, or until softened and golden.
Return the cooked veg to the pan and stir in the fresh and tinned tomatoes, the balsamic and a good pinch of sea salt and black pepper.
Mix well, breaking up the tomatoes with the back of a spoon. Cover the pan and simmer over a low heat for 30 to 35 minutes, or until reduced, sticky and sweet.
Tear in the basil leaves, finely grate in the lemon zest and adjust the seasoning, if needed. Serve with a hunk of bread or steamed rice.
</EXAMPLE_INPUT_2>

<EXAMPLE_OUTPUT_2>
{
"ingredients": [
  "onions",
  "garlic",
  "aubergines",
  "courgettes",
  "peppers",
  "tomatoes",
  "basil",
  "2 tablespoons of oil",
  "thyme",
  "tinned tomatoes",
  "balsamic vinegar",
  "a good pinch of sea salt",
  "black pepper",
  "lemon"
  ]
}
</EXAMPLE_OUTPUT_2>
"""

prompt_steps = """
You are an embedded NLP data parser for an AR cooking assistant state machine. 
Your ONLY task is to convert raw recipe text into a sequential JSON array of step objects.

<RULES>
1. OUTPUT FORMAT: Return strictly a valid JSON object with a single key "steps" containing an array of step objects: {"steps": [...]}. No markdown tags, no explanations.
2. ALLOWED YOLO CLASSES: In the `action_ingredients` dictionary inside the steps, you can ONLY use these exact classes in `yolo_class`: ["cucumber", "garlic_clove", "onion", "pepper", "tomato"]. Ignore any other ingredients for YOLO.
3. ALLOWED ACTIONS: The `action` key inside `action_ingredients` MUST be strictly chosen from this list. Pick the action by its meaning, not by the verb used in the text:
   - "slice": cut crosswise into rounds or slices (e.g., "sliced", "rounds", "rings", "into 1/2 cm slices").
   - "strips": cut lengthwise into long, thin pieces (e.g., "strips", "julienne", "matchsticks", "lengthwise").
   - "halve": cut into two halves only (e.g., "halved", "cut in half").
   - "dice": cut into small, even cubes (e.g., "diced", "cubes", "cubed").
   - "chop": cut into rough pieces of unspecified shape (e.g., "chopped", "roughly cut", "wedges", "pieces").
   - "mince": chop very finely (e.g., "minced", "finely chopped" garlic).
   - "crush": press with the flat side of a knife (e.g., "crushed", "smashed").
   - "feathers": thin lengthwise slices of an onion half (e.g., "petals", "feathers", "sliced from root to tip").
   If the text names two actions for one ingredient (e.g., "cut into wedges, then into pieces"), use the action describing the FINAL shape.
4. ASSISTANCE MODE: Use "vision" ONLY if the step involves cutting/preparing an explicitly allowed YOLO ingredient. Use "timer" if the step involves waiting, boiling, baking, or frying. Use "manual" for ALL other instructions (e.g., stirring, mixing, plating, or cutting non-YOLO ingredients like bread/cheese).
5. TIME: Convert all timer values to seconds in `timer_duration_sec`.
6. CRITICAL ATOMICITY: Create a STRICTLY separate step for EVERY single cutting action and EVERY single YOLO ingredient. 1 Step = 1 Action = 1 YOLO Class. NEVER group cutting an onion and cutting a pepper into the same step. Separate all preparation ("vision") from cooking ("timer").
7. LANGUAGE: Generate the `user_instruction` strictly in English based on the original text. Look for cutting instructions even if they are hidden in the ingredients list.
</RULES>

<EXAMPLE_INPUT>
You Will Need
2 tablespoons olive oil
1 pound (450g) chicken breast
1 pound bell peppers, cut into strips (3 medium)
1 large onion, sliced into half-moons
1 tablespoon minced garlic, about 3 cloves
2 limes

Directions
Season the chicken with salt and fajita seasoning. Set aside for 20 to 30 minutes.
Heat 2 teaspoons of the oil in a wide skillet over medium-high heat. Add the chicken and cook until golden, 2 to 3 minutes. Flip the chicken, reduce the heat to low, cover the skillet and cook for 10 to 15 minutes. Transfer the chicken to a plate.
Add the onions, peppers, garlic, and a pinch of salt to the skillet. Cook, stirring, until the veggies start to soften, about 5 minutes.
Slice the chicken, arrange it on the peppers and onions and finish with a squeeze of lime.
</EXAMPLE_INPUT>

<EXAMPLE_OUTPUT>
{
"steps":[
  {
    "step_number": "1",
    "user_instruction": "Cut the bell peppers into strips.",
    "assistance_mode": "vision",
    "action_ingredients": {"yolo_class": "pepper", "action": "strips"},
    "timer_duration_sec": null
  },
  {
    "step_number": "2",
    "user_instruction": "Slice the onion into half-moons.",
    "assistance_mode": "vision",
    "action_ingredients": {"yolo_class": "onion", "action": "slice"},
    "timer_duration_sec": null
  },
  {
    "step_number": "3",
    "user_instruction": "Mince 3 garlic cloves.",
    "assistance_mode": "vision",
    "action_ingredients": {"yolo_class": "garlic_clove", "action": "mince"},
    "timer_duration_sec": null
  },
  {
    "step_number": "4",
    "user_instruction": "Season the chicken with salt and fajita seasoning.",
    "assistance_mode": "manual",
    "action_ingredients": {},
    "timer_duration_sec": null
  },
  {
    "step_number": "5",
    "user_instruction": "Set the chicken aside for 20 to 30 minutes.",
    "assistance_mode": "timer",
    "action_ingredients": {},
    "timer_duration_sec": 1200
  },
  {
    "step_number": "6",
    "user_instruction": "Heat 2 teaspoons of oil in a wide skillet over medium-high heat and add the chicken.",
    "assistance_mode": "manual",
    "action_ingredients": {},
    "timer_duration_sec": null
  },
  {
    "step_number": "7",
    "user_instruction": "Cook the chicken until golden, 2 to 3 minutes.",
    "assistance_mode": "timer",
    "action_ingredients": {},
    "timer_duration_sec": 120
  },
  {
    "step_number": "8",
    "user_instruction": "Flip the chicken, reduce the heat to low, cover the skillet and cook for 10 to 15 minutes. Transfer the chicken to a plate.",
    "assistance_mode": "timer",
    "action_ingredients": {},
    "timer_duration_sec": 600
  },
  {
    "step_number": "9",
    "user_instruction": "Add the onions, peppers, garlic and a pinch of salt to the skillet.",
    "assistance_mode": "manual",
    "action_ingredients": {},
    "timer_duration_sec": null
  },
  {
    "step_number": "10",
    "user_instruction": "Cook, stirring, until the vegetables start to soften, about 5 minutes.",
    "assistance_mode": "timer",
    "action_ingredients": {},
    "timer_duration_sec": 300
  },
  {
    "step_number": "11",
    "user_instruction": "Slice the chicken, arrange it on the peppers and onions and finish with a squeeze of lime.",
    "assistance_mode": "manual",
    "action_ingredients": {},
    "timer_duration_sec": null
  }]
}
</EXAMPLE_OUTPUT>
"""

last_stats = {}

def standardize_recipe(system_prompt, model_name, recipe_text:str, keep_alive="5m"):
  """Zwraca odpowiedź lokalnego modelu

    system_prompt - instrukcja dla modelu.
    model_name - nazwa modelu w Ollama, np. "gemma4:e4b".
    recipe_text - tekst przepisu.
    keep_alive - czas utrzymania modelu w pamięci po wywołaniu; 0 zwalnia VRAM od razu.
  
  """
  global last_stats
  response: ChatResponse = chat(
    model=f'{model_name}',
    messages=[
      {
          'role':'system',
          'content': f'{system_prompt}'
      },
      {
        'role': 'user',
        'content': f'{recipe_text}',
      },
    ],
    options={"temperature": 0.1,'num_predict': 2048,'num_ctx': 8192},
    format='json',
    keep_alive=keep_alive,
    think=False
  )

  last_stats = {    #statystyki zbierane podczas testów nlp
      "prompt_tokens": response.prompt_eval_count,
      "output_tokens": response.eval_count,
      "tokens_per_s": round(response.eval_count / (response.eval_duration / 1e9), 1)
                      if response.eval_duration else None,
    }
  
  return response['message']['content']

#dostępne akcje jakie może zwrócić model
ACTIONS = {'chop', 'dice', 'slice', 'crush', 'mince', 'halve', "strips", "feathers"}

CLASS_MAP = {"onion_half": "onion", "tomato_half": "tomato",
             "pepper_slice": "pepper", "garlic": "garlic_clove"}

#klasy które może zwrócić model przed rozszerzeniem
YOLO_CLASSES = {"cucumber", "garlic_clove", "onion", "pepper", "tomato"} 

def unwrap(data, key):
  """Wyciąga listę spod klucza niezależnie od tego, czy model zwrócił słownik, listę czy pojedynczy element."""
  if isinstance(data, dict) and key in data:
        return data[key]
  if isinstance(data, list):
    if data and isinstance(data[0], dict) and key in data[0]:
        return data[0][key]
    return data
  return [data]



def to_sec(value):
  """Zamienia czas minutnika na dodatnią liczbę sekund lub None."""
  try:
    sec = int(float(value))
  except (TypeError, ValueError):
    return None
  return sec if sec > 0 else None


def valid_action(ai):
    """Sprawdza parę (klasa składnika, czynność) zwróconą przez model.
    Sprowadza ewentualne klasy pośrednie do klas bazowych.
    """
    if isinstance(ai, list):
        ai = next((a for a in ai if isinstance(a, dict)), None)
    if not isinstance(ai, dict):
        return None
    cls, act = ai.get("yolo_class"), ai.get("action")
    cls = CLASS_MAP.get(cls,cls)
    if cls in YOLO_CLASSES and act in ACTIONS:
        return {"yolo_class": cls, "action": act}
    return None



def create_json_recipe(steps_raw, ingredients_raw):
  """Łączy odpowiedzi modelu (kroki i składniki) w przepis i waliduje go.

    Kroki bez instrukcji są pomijane, numeracja jest nadawana od nowa,
    a tryb pomocy wynika z zawartości kroku: poprawna czynność -> "vision",
    czas -> "timer", w pozostałych przypadkach "manual"."""

  
  ingredients = unwrap(json.loads(ingredients_raw), "ingredients")
  steps:Any = unwrap(json.loads(steps_raw), "steps")

  #lista składników
  ingredients_list = [str(i).strip() for i in ingredients if str(i).strip()] 

  sanitized_steps: List[Dict[str, Any]] = []

  for step in steps:
    if not isinstance(step, dict):
      continue

    action = valid_action(step.get("action_ingredients"))
    instruct = str(step.get("user_instruction") or "").strip()
    timer = to_sec(step.get("timer_duration_sec"))

    if not instruct:
      continue
    
    if action:
      mode = "vision"
    elif timer:
      mode = "timer"
    else:
      mode = "manual"

    sanitized_steps.append({
          "step_number": str(len(sanitized_steps) + 1),     
          "user_instruction": instruct,
          "assistance_mode": mode,
          "action_ingredients": action if mode == "vision" else {},
          "timer_duration_sec": timer,
      })

  if not sanitized_steps:
    raise ValueError("Brak poprawnych krokow w odpowiedzi modelu")

  final_dict = {
      "ingredients":ingredients_list,
      "steps":sanitized_steps
  }

  return final_dict
