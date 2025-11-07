# meal planner using GA
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools, algorithms

# Config
TRAIN_CSV = r"C:\Users\jeeva\OneDrive\Documents\aston uni\DG4COM Computational Intelligence\foods_train.csv"
N_POP = 150
N_GEN = 150
CX_PB = 0.7
MUT_PB = 0.3
MAX_WEIGHT_KG = 0.5
MIN_WEIGHT_KG = 0.0

# all nutrients we need
NUTRIENT_COLS = [
    "Calories","Complex_carbs","Simple_carbs","Protein","Sat_fat","Unsat_fat",
    "VitA","VitB","VitC","Iron","Magnesium","Phosphorus","Potassium","Sodium",
    "Zinc","Manganese","Selenium","Fiber"
]

# Load data
df = pd.read_csv(TRAIN_CSV, index_col=0)
df = df.T  # transpose so foods are rows

# check for missing nutrients
missing = [c for c in NUTRIENT_COLS if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

foods = df.index.tolist()
n_foods = len(foods)

PER100_TO_KG_MULT = 10.0  # convert per-100g to per-kg

# --- Fitness functions ---
def meal_totals_from_weights(weights):
    # calculate total nutrients from food weights
    arr = np.array(weights)
    totals = (df.values.T * (arr * PER100_TO_KG_MULT)).sum(axis=1)
    return pd.Series(totals, index=df.columns)

def calories_from_macros(meal_totals):
    # protein and carbs = 4 cal/g, fat = 9 cal/g
    protein_g = meal_totals["Protein"]
    carbs_g = meal_totals["Complex_carbs"] + meal_totals["Simple_carbs"]
    fat_g = meal_totals["Sat_fat"] + meal_totals["Unsat_fat"]
    return protein_g * 4.0 + carbs_g * 4.0 + fat_g * 9.0

def fitness_components(meal_totals):
    # break down fitness into components
    # TODO: maybe add more vitamins later?
    cal = calories_from_macros(meal_totals)

    # cal score - best if 500-800
    if 500 <= cal <= 800:
        cal_score = 1.0
    else:
        if cal < 500:
            cal_score = cal / 500.0
        else:
            cal_score = max(0.0, 1.0 - (cal - 800.0) / 800.0)

    # macros - good stuff vs bad stuff
    macro_good = meal_totals["Protein"] + meal_totals["Complex_carbs"] + meal_totals["Unsat_fat"]
    macro_bad = meal_totals["Simple_carbs"] + meal_totals["Sat_fat"]
    macro_ratio = (macro_good + 1.0) / (macro_bad + 1.0)
    macro_score = np.tanh(macro_ratio / 60.0)  # relaxed a bit

    # vitamins - B and C good, too much A bad
    vit_water = meal_totals["VitB"] + meal_totals["VitC"]
    vit_fat = meal_totals["VitA"]
    vit_score = np.tanh(vit_water / 100.0) - 0.5 * np.tanh(vit_fat / 500.0)

    # minerals
    minerals_good = (meal_totals["Iron"] + meal_totals["Magnesium"] + meal_totals["Phosphorus"] +
                    meal_totals["Potassium"] + meal_totals["Zinc"] + meal_totals["Manganese"] +
                    meal_totals["Selenium"])
    minerals_bad = meal_totals["Sodium"]
    mineral_score = np.tanh(minerals_good / 300.0) - np.tanh(minerals_bad / 300.0)

    fiber_score = np.tanh(meal_totals["Fiber"] / 10.0)

    return cal_score, macro_score, vit_score, mineral_score, fiber_score

def overall_fitness(weights):
    # main fitness function
    meal_totals = meal_totals_from_weights(weights)
    cal_score, macro_score, vit_score, mineral_score, fiber_score = fitness_components(meal_totals)

    # weighted combination - calories and macros matter most
    fitness = (0.35 * cal_score + 0.30 * macro_score + 
               0.15 * vit_score + 0.15 * mineral_score + 0.05 * fiber_score)

    # diversity bonus - want 7-10 foods
    arr = np.array(weights)
    food_diversity = np.count_nonzero(arr > 0.02)
    
    if food_diversity >= 10:
        diversity_bonus = 1.08
    elif food_diversity >= 7:
        diversity_bonus = 1.05
    elif food_diversity >= 5:
        diversity_bonus = 1.00
    else:
        diversity_bonus = 0.95
    
    fitness *= diversity_bonus

    # penalize if calories way off
    cal_from_macros = calories_from_macros(meal_totals)
    if cal_from_macros < 500 or cal_from_macros > 800:
        if cal_from_macros < 400 or cal_from_macros > 1000:
            fitness *= 0.1
        else:
            fitness *= 0.5

    if np.isnan(fitness):
        fitness = -1.0

    return (fitness,)

# --- GA Setup ---
# clear old definitions
if hasattr(creator, "FitnessMax"):
    del creator.FitnessMax
if hasattr(creator, "Individual"):
    del creator.Individual

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

def init_diverse_individual():
    # start with diverse meals (6-12 foods)
    individual = [0.0] * n_foods
    n_foods_to_include = random.randint(6, 12)
    selected_foods = random.sample(range(n_foods), n_foods_to_include)
    
    for idx in selected_foods:
        individual[idx] = random.uniform(0.02, MAX_WEIGHT_KG * 0.5)
    
    return creator.Individual(individual)

toolbox.register("individual", init_diverse_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", overall_fitness)

def cxBlend_clamped(ind1, ind2, alpha=0.5):
    # blend crossover with bounds checking
    tools.cxBlend(ind1, ind2, alpha)
    for i in range(len(ind1)):
        ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind1[i]))
        ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind2[i]))
    return ind1, ind2

toolbox.register("mate", cxBlend_clamped, alpha=0.4)

# mutation operator
def mut_weights(individual, mu=0.0, sigma=0.08, indpb=0.2, zero_prob=0.05, swap_prob=0.05, introduce_prob=0.08):
    # gaussian mutation
    for i in range(len(individual)):
        if random.random() < indpb:
            individual[i] += random.gauss(mu, sigma)
            if individual[i] < MIN_WEIGHT_KG: individual[i] = MIN_WEIGHT_KG
            if individual[i] > MAX_WEIGHT_KG: individual[i] = MAX_WEIGHT_KG
        
        # zero out tiny weights
        if random.random() < zero_prob and individual[i] < 0.03:
            individual[i] = 0.0
        
        # swap weights between foods sometimes
        if random.random() < swap_prob and individual[i] > 0.03:
            j = random.randint(0, len(individual) - 1)
            if j != i:
                transfer = individual[i] * random.uniform(0.4, 0.8)
                individual[i] -= transfer
                individual[j] = min(MAX_WEIGHT_KG, individual[j] + transfer)
    
    # add new foods occasionally
    if random.random() < introduce_prob:
        unused_idx = [i for i, w in enumerate(individual) if w < 0.01]
        if unused_idx:
            new_food = random.choice(unused_idx)
            individual[new_food] = random.uniform(0.02, 0.1)
    
    return (individual,)

toolbox.register("mutate", mut_weights, mu=0.0, sigma=0.08, indpb=0.2, zero_prob=0.05, swap_prob=0.05, introduce_prob=0.08)
toolbox.register("select", tools.selTournament, tournsize=3)

# --- Main evolution ---
def evolve_and_report(pop_size=N_POP, ngen=N_GEN, cxpb=CX_PB, mutpb=MUT_PB, verbose=True):
    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    if verbose:
        print(f"\n{'='*60}")
        print(f"Starting GA")
        print(f"Pop: {pop_size}, Gen: {ngen}, Cx: {cxpb}, Mut: {mutpb}")
        print(f"{'='*60}\n")

    # run GA
    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=cxpb, mutpb=mutpb,
                                   ngen=ngen, stats=stats, halloffame=hof, verbose=False)

    best = hof[0]
    best_totals = meal_totals_from_weights(best)
    best_cal_from_macros = calories_from_macros(best_totals)
    
    # show progress every 25 gens
    if verbose:
        print("\n--- Evolution Progress ---")
        print(f"Gen    | Avg Fit    | Max Fit    | Std")
        print("-" * 50)
        for i, record in enumerate(log):
            if i % 25 == 0 or i == len(log) - 1:
                print(f"{i:3d}    | {record['avg']:10.6f} | {record['max']:10.6f} | {record['std']:6.4f}")
        print()

    # get foods with weight > 20g
    threshold = 0.02
    weights = np.array(best)
    included_idx = np.where(weights > threshold)[0]
    meal_items = []
    for i in included_idx:
        name = foods[i]
        w = float(weights[i])
        meal_items.append((name, round(w, 3)))

    if len(meal_items) == 0:  # edge case
        top_idx = np.argsort(weights)[-2:]
        meal_items = [(foods[i], round(float(weights[i]), 3)) for i in top_idx]

    # print results
    print("\n" + "="*60)
    print("=== BEST MEAL ===")
    print("="*60)
    
    print("\nFoods:")
    for name, w in meal_items:
        print(f"  {name}: {w} kg")
    
    cal_score, macro_score, vit_score, mineral_score, fiber_score = fitness_components(best_totals)
    
    print(f"\nTotal Calories: {best_cal_from_macros:.0f} kcal")
    
    # nutrition breakdown
    print("\nNutrition:")
    print(f"  Protein: {best_totals['Protein']:.1f}g")
    print(f"  Complex carbs: {best_totals['Complex_carbs']:.1f}g")
    print(f"  Unsat fat: {best_totals['Unsat_fat']:.1f}g")
    print(f"  Sat fat: {best_totals['Sat_fat']:.1f}g")
    print(f"  Simple carbs: {best_totals['Simple_carbs']:.1f}g")
    print(f"  Vitamins (B+C): {best_totals['VitB']:.1f} + {best_totals['VitC']:.1f}")
    print(f"  Sodium: {best_totals['Sodium']:.1f}mg")
    print(f"  Fiber: {best_totals['Fiber']:.1f}g")
    
    print(f"\nFitness Score: {best.fitness.values[0]:.2f}")
    
    if 500 <= best_cal_from_macros <= 800:
        print(f"Calories OK (500-800 range)")
    else:
        print(f"WARNING: Calories outside target ({best_cal_from_macros:.0f} kcal)")
    
    print("="*60)
    
    return meal_items, best_totals, best, log

# Run it
if __name__ == "__main__":
    # print("Debug: starting evolution...")  # TODO: remove debug
    meal_items, totals, individual, log = evolve_and_report()