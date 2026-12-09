"""Deterministyczne rozszerzanie przepisu o podkroki na podstawie pliku techniques.json."""
import json
import os

def load_json(filepath):
    if not os.path.exists(filepath):
        print(f"Nie znaleziono pliku {filepath}")
        return None
    with open(filepath, 'r', encoding='utf-8') as file:
        return json.load(file)

def save_json(data, filepath):
    with open(filepath, 'w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
    print(f"Pomyślnie zapisano rozbudowany przepis w: {filepath}")


def expand_recipe(raw_recipe, techniques_data_or_path):
    """Rozkłada kroki przepisu na czynności elementarne.

    Krok jest rozszerzany, gdy jego para (czynność, składnik) występuje w pliku
    technik. Każdy podkrok otrzymuje numer, czynność i cel nakładki,
    liczbę cięć oraz opis. Minutnik pozostaje tylko w ostatnim podkroku.
    Kroki bez definicji są kopiowane bez zmian.
    
    raw_recipe - przepis z create_json_recipe.
    techniques_data_or_path - ścieżka do techniques.json lub wczytany słownik.
    """

    if isinstance(techniques_data_or_path, str):
        with open(techniques_data_or_path, "r", encoding="utf-8") as f:
            techniques = json.load(f)
    else:
        techniques = techniques_data_or_path
    expanded_steps = []
    
    for original_step in raw_recipe.get("steps", []):
        main_step_num = original_step.get("step_number")
        action_ingredients = original_step.get("action_ingredients", {})
        
        needs_expansion = False
        
        if action_ingredients:
            action = action_ingredients.get("action")
            target = action_ingredients.get("yolo_class")
            
            if action in techniques and target in techniques[action]:
                needs_expansion = True
                sub_steps = techniques[action][target]
                
                for sub_idx, sub_step in enumerate(sub_steps):
                    new_step = original_step.copy()
                    
                    if len(sub_steps) > 1:
                        new_step["step_number"] = f"{main_step_num}.{sub_idx + 1}"
                    
                    
                    if sub_idx != len(sub_steps) - 1:
                        new_step["timer_duration_sec"] = None
                        
                    new_action_ingredient = action_ingredients.copy()
                    new_action_ingredient["action"] = sub_step.get("action")
                    new_action_ingredient["yolo_class"] = sub_step.get("target")
                    new_action_ingredient["slices"] = sub_step.get("slices", 0)
                    new_action_ingredient["description"] = sub_step.get("description")
                    
                    new_step["action_ingredients"] = new_action_ingredient
                    expanded_steps.append(new_step)
                    
        if not needs_expansion:
            new_step = original_step.copy()
            new_step["step_number"] = str(main_step_num)
            
            if action_ingredients:
                new_ai = action_ingredients.copy()
                if "slices" not in new_ai:
                    new_ai["slices"] = 0
                new_step["action_ingredients"] = new_ai
            else:
                new_step["action_ingredients"] = {}
                
            expanded_steps.append(new_step)

    final_recipe = {
        "ingredients": raw_recipe.get("ingredients", []),
        "steps": expanded_steps
    }
    
    return final_recipe
