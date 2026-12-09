"""Menu główne programu"""
import customtkinter as ctk
from tkinter import filedialog
import json
import recipe_model
import recipe_expander
import os
import controller

MODEL_NAME = 'gemma4:e4b'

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




class MainMenu(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Kuchenny Asystent")
        self.geometry("900x600")

        self.start_cooking = False
        self.recipe_data = None
        self.steps_data = None
        self.list_data = None

        self.label = ctk.CTkLabel(self, text="Wybierz przepis do ugotowania", font=("Arial", 20))
        self.label.pack(pady=20)

        self.btn_load = ctk.CTkButton(self, text="Wczytaj przepis", command=self.load_file)
        self.btn_load.pack(pady=10)

        self.textbox = ctk.CTkTextbox(self, width=500, height=400)
        self.textbox.pack(pady=2)

        self.btn_start = ctk.CTkButton(self, text="Rozpocznij Gotowanie", 
                                       command=self.launch_ar, state="disabled", fg_color="green")
        self.btn_start.pack(pady=20)

    def load_file(self):
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
        recipes_folder = os.path.join(current_script_dir, "recipes")
        extended_techniques = os.path.join(current_script_dir, "techniques.json")

        filepath = filedialog.askopenfilename(
            initialdir=recipes_folder,
            filetypes=[("Pliki Przepisów", "*.json *.txt")]
        )
        if not filepath:
            return

        try:
            if filepath.endswith(".json"):
                with open(filepath, "r", encoding="utf-8") as f:
                    self.recipe_data = json.load(f)
            elif filepath.endswith(".txt"):
                with open(filepath, "r", encoding="utf-8") as f:
                    recipe_text = f.read()

                base_name = os.path.splitext(filepath)[0]
                new_json_path = base_name + ".json"
                self.steps_data = recipe_model.standardize_recipe(recipe_model.prompt_steps, MODEL_NAME, recipe_text)
                self.list_data = recipe_model.standardize_recipe(recipe_model.prompt_list, MODEL_NAME, recipe_text, keep_alive=0)
                self.recipe_data = recipe_model.create_json_recipe(self.steps_data, self.list_data)


                if self.recipe_data is None:
                    raise ValueError("Nie udało się przetworzyć przepisu (brak danych z modelu)")

                if not os.path.exists(extended_techniques):
                    raise FileNotFoundError(f"Nie znaleziono pliku z podkrokami technik: {os.path.basename(extended_techniques)}")
                
                self.recipe_data = recipe_expander.expand_recipe(self.recipe_data, extended_techniques)
                save_json(self.recipe_data, new_json_path)
                
            if "steps" not in self.recipe_data or "ingredients" not in self.recipe_data:
                raise ValueError("Błędny format przepisu")

            self.textbox.delete("1.0", "end")
            self.textbox.insert("0.0", "Poprawnie wczytano przepis!")
            self.btn_start.configure(state="normal")

        except Exception as e:
            self.textbox.delete("1.0", "end")
            self.textbox.insert("0.0", f"Błąd wczytywania: {str(e)}")
        
        return True

    def launch_ar(self):
        self.start_cooking = True
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    while True:
        app = MainMenu()
        app.mainloop()

        if not app.start_cooking:
            print("Zamykanie programu.")
            break
        controller.launch_ar(app.recipe_data)
