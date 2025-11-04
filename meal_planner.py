# meal_ga_discrete.py
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools, algorithms

# ---------------------------
# Configuration / Defaults
# ---------------------------
TRAIN_CSV = r"C:\Users\jeeva\OneDrive\Documents\aston uni\DG4COM Computational Intelligence\foods_train.csv"
N_POP = 150  # Population size
N_GEN = 150  # Number of generations
CX_PB = 0.7  # Crossover probability
MUT_PB = 0.3  # Mutation probability
MAX_WEIGHT_KG = 0.5   # per-food upper bound (kg)
MIN_WEIGHT_KG = 0.0   # allow zero -> food not in meal

# Nutrient columns expected (exact names)
NUTRIENT_COLS = [
    "Calories","Complex_carbs","Simple_carbs","Protein","Sat_fat","Unsat_fat",
    "VitA","VitB","VitC","Iron","Magnesium","Phosphorus","Potassium","Sodium",
    "Zinc","Manganese","Selenium","Fiber"
]

# ---------------------------
# Load data
# ---------------------------
df = pd.read_csv(TRAIN_CSV, index_col=0)  # nutrients x foods
# Input format expected: rows = nutrients, columns = foods
# transpose so each food is a row
df = df.T

# quick check columns
missing = [c for c in NUTRIENT_COLS if c not in df.columns]
if missing:
    raise ValueError(f"Input CSV missing expected nutrient columns: {missing}")

foods = df.index.tolist()
n_foods = len(foods)

# Helper: convert per-100g value to per-kg multiplier factor: per100g * (kg*10) => per food contribution = per100g * (weight_kg*10)
PER100_TO_KG_MULT = 10.0

# ---------------------------
# Nutrition / fitness helpers
# ---------------------------
def meal_totals_from_weights(weights):
    """
    weights: list/array of length n_foods containing weight in kg for each food (0 allowed)
    returns: pandas Series of total nutrient amounts for the whole meal (units per dataset assumptions)
    """
    arr = np.array(weights)
    # compute nutrient totals: for each food: per100g * (weight_kg*10)
    # df[nutrient] is per100g
    totals = (df.values.T * (arr * PER100_TO_KG_MULT)).sum(axis=1)  # shape: (n_nutrients,)
    return pd.Series(totals, index=df.columns)

def calories_from_macros(meal_totals):
    """
    Compute calories from macronutrients using totals in grams:
    - protein: 4 kcal/g
    - carbohydrates (simple + complex): 4 kcal/g
    - fat (sat + unsat): 9 kcal/g
    meal_totals: Series with Protein, Complex_carbs, Simple_carbs, Sat_fat, Unsat_fat
    """
    protein_g = meal_totals["Protein"]
    carbs_g = meal_totals["Complex_carbs"] + meal_totals["Simple_carbs"]
    fat_g = meal_totals["Sat_fat"] + meal_totals["Unsat_fat"]
    kcal = protein_g * 4.0 + carbs_g * 4.0 + fat_g * 9.0
    return kcal

def fitness_components(meal_totals):
    """
    Compute component scores based on your rules:
      - calorie_score: 1 when 500-800 kcal (from macronutrients), penalize otherwise
      - macro_score: reward high protein, complex carbs, unsat fat; penalize sat fat and simple carbs
      - vitamin_score: reward B & C (water-soluble), penalize excessive A (fat-soluble)
      - mineral_score: reward useful minerals, penalize sodium
      - fiber_score: reward fiber
    Returns tuple of (cal_score, macro_score, vit_score, mineral_score, fiber_score, sparsity_penalty_base)
    """
    # calories computed from macros
    cal = calories_from_macros(meal_totals)

    # Calorie score
    if 500 <= cal <= 800:
        cal_score = 1.0
    else:
        # proportional penalty outside range
        if cal < 500:
            cal_score = cal / 500.0  # 0..1
        else:
            # above 800: linear falloff, cap at 0
            cal_score = max(0.0, 1.0 - (cal - 800.0) / 800.0)

    # Macros - using softer scoring to allow more food combinations
    macro_good = meal_totals["Protein"] + meal_totals["Complex_carbs"] + meal_totals["Unsat_fat"]
    macro_bad = meal_totals["Simple_carbs"] + meal_totals["Sat_fat"]
    # Avoid division by zero: use ratio and squash
    macro_ratio = (macro_good + 1.0) / (macro_bad + 1.0)
    macro_score = np.tanh(macro_ratio / 60.0)  # Relaxed from 50 to 60 for softer scoring

    # Vitamins
    vit_water = meal_totals["VitB"] + meal_totals["VitC"]  # reward higher
    vit_fat = meal_totals["VitA"]  # penalize excess
    vit_score = np.tanh(vit_water / 100.0) - 0.5 * np.tanh(vit_fat / 500.0)

    # Minerals
    minerals_good = (
        meal_totals["Iron"] + meal_totals["Magnesium"] + meal_totals["Phosphorus"] +
        meal_totals["Potassium"] + meal_totals["Zinc"] + meal_totals["Manganese"] +
        meal_totals["Selenium"]
    )
    minerals_bad = meal_totals["Sodium"]
    mineral_score = np.tanh(minerals_good / 300.0) - np.tanh(minerals_bad / 300.0)

    # Fiber
    fiber_score = np.tanh(meal_totals["Fiber"] / 10.0)

    return cal_score, macro_score, vit_score, mineral_score, fiber_score

def overall_fitness(weights):
    """
    Return fitness value (higher better). 
    Balances nutritional requirements with food diversity.
    """
    meal_totals = meal_totals_from_weights(weights)
    cal_score, macro_score, vit_score, mineral_score, fiber_score = fitness_components(meal_totals)

    # Combine scores - ALIGNED WITH SPEC: prioritize calories and macros
    fitness = (
        0.35 * cal_score +      # High priority: 500-800 kcal range
        0.30 * macro_score +    # High priority: good macros (protein, complex carbs, unsat fat)
        0.15 * vit_score +      # Medium: vitamins B&C high, A safe
        0.15 * mineral_score +  # Medium: minerals balanced, sodium low
        0.05 * fiber_score      # Lower: fiber bonus
    )

    # Diversity reward (moderate - not too aggressive)
    arr = np.array(weights)
    food_diversity = np.count_nonzero(arr > 0.02)  # Foods with >20g
    
    if food_diversity >= 10:
        diversity_bonus = 1.08  # 8% bonus for high variety
    elif food_diversity >= 7:
        diversity_bonus = 1.05  # 5% bonus for good variety
    elif food_diversity >= 5:
        diversity_bonus = 1.00  # Neutral
    else:
        diversity_bonus = 0.95  # Slight penalty for too few
    
    fitness *= diversity_bonus

    # STRICT CALORIE ENFORCEMENT (per spec: 500-800 kcal)
    cal_from_macros = calories_from_macros(meal_totals)
    if cal_from_macros < 500 or cal_from_macros > 800:
        # Heavy penalty if outside target range
        if cal_from_macros < 400 or cal_from_macros > 1000:
            fitness *= 0.1  # Extreme penalty
        else:
            fitness *= 0.5  # Moderate penalty for being close but not in range

    # ensure numeric stability
    if np.isnan(fitness):
        fitness = -1.0

    return (fitness,)

# ---------------------------
# GA Setup (DEAP) - FIXED
# ---------------------------
# Clear previous definitions to avoid warnings
if hasattr(creator, "FitnessMax"):
    del creator.FitnessMax
if hasattr(creator, "Individual"):
    del creator.Individual

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

# DIVERSITY IMPROVEMENT: Initialize with more variety
def init_diverse_individual():
    """Create individual with diverse food selection"""
    individual = [0.0] * n_foods
    # Select 6-12 different foods per meal
    n_foods_to_include = random.randint(6, 12)
    selected_foods = random.sample(range(n_foods), n_foods_to_include)
    
    # Distribute weights
    for idx in selected_foods:
        individual[idx] = random.uniform(0.02, MAX_WEIGHT_KG * 0.5)
    
    return creator.Individual(individual)

toolbox.register("individual", init_diverse_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("evaluate", overall_fitness)

# FIX 1: Add clamping wrapper for crossover
def cxBlend_clamped(ind1, ind2, alpha=0.5):
    """Blend crossover with clamping to ensure valid weight range"""
    tools.cxBlend(ind1, ind2, alpha)
    # Clamp both individuals
    for i in range(len(ind1)):
        ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind1[i]))
        ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind2[i]))
    return ind1, ind2

toolbox.register("mate", cxBlend_clamped, alpha=0.4)

# mutation: balanced mutation
def mut_weights(individual, mu=0.0, sigma=0.08, indpb=0.2, zero_prob=0.05, swap_prob=0.05, introduce_prob=0.08):
    for i in range(len(individual)):
        if random.random() < indpb:
            individual[i] += random.gauss(mu, sigma)
            # clamp
            if individual[i] < MIN_WEIGHT_KG: individual[i] = MIN_WEIGHT_KG
            if individual[i] > MAX_WEIGHT_KG: individual[i] = MAX_WEIGHT_KG
        
        # Zero out small values
        if random.random() < zero_prob and individual[i] < 0.03:
            individual[i] = 0.0
        
        # Swap weights between foods
        if random.random() < swap_prob and individual[i] > 0.03:
            j = random.randint(0, len(individual) - 1)
            if j != i:
                transfer = individual[i] * random.uniform(0.4, 0.8)
                individual[i] -= transfer
                individual[j] = min(MAX_WEIGHT_KG, individual[j] + transfer)
    
    # Introduce new random foods occasionally
    if random.random() < introduce_prob:
        unused_idx = [i for i, w in enumerate(individual) if w < 0.01]
        if unused_idx:
            new_food = random.choice(unused_idx)
            individual[new_food] = random.uniform(0.02, 0.1)
    
    return (individual,)

toolbox.register("mutate", mut_weights, mu=0.0, sigma=0.08, indpb=0.2, zero_prob=0.05, swap_prob=0.05, introduce_prob=0.08)
toolbox.register("select", tools.selTournament, tournsize=3)

# ---------------------------
# Evolution routine
# ---------------------------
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
        print(f"Starting Evolutionary Algorithm")
        print(f"Population: {pop_size}, Generations: {ngen}")
        print(f"Crossover Prob: {cxpb}, Mutation Prob: {mutpb}")
        print(f"{'='*60}\n")

    # run simple EA with elitism
    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=cxpb, mutpb=mutpb,
                                   ngen=ngen, stats=stats, halloffame=hof, verbose=False)

    best = hof[0]
    best_totals = meal_totals_from_weights(best)
    best_cal_from_macros = calories_from_macros(best_totals)
    
    # Print evolution progress
    if verbose:
        print("\n--- EVOLUTION PERFORMANCE ---")
        print(f"Generation | Avg Fitness | Max Fitness | Std Dev")
        print("-" * 55)
        # Show every 25th generation
        for i, record in enumerate(log):
            if i % 25 == 0 or i == len(log) - 1:
                print(f"Gen {i:3d}    | {record['avg']:11.6f} | {record['max']:11.6f} | {record['std']:7.4f}")
        print()

    # Build neat meal output: list only foods with weight > threshold (e.g. 0.02 kg)
    threshold = 0.02  # 20 g minimum to include
    weights = np.array(best)
    included_idx = np.where(weights > threshold)[0]
    meal_items = []
    for i in included_idx:
        name = foods[i]
        w = float(weights[i])
        meal_items.append((name, round(w, 3)))

    # If no items passed threshold, pick top 2 weights
    if len(meal_items) == 0:
        top_idx = np.argsort(weights)[-2:]
        meal_items = [(foods[i], round(float(weights[i]), 3)) for i in top_idx]

    # Print results: ALIGNED WITH SPEC FORMAT
    print("\n" + "="*60)
    print("=== OPTIMAL MEAL ===")
    print("="*60)
    
    print("\nMeal items:")
    for name, w in meal_items:
        print(f"  ({name}, {w})")
    
    # Calculate health metrics
    cal_score, macro_score, vit_score, mineral_score, fiber_score = fitness_components(best_totals)
    
    print(f"\nTotal: {best_cal_from_macros:.0f} kcal")
    
    # Health summary (per spec)
    print("\nHealth Profile:")
    print(f"  ✓ Protein: {best_totals['Protein']:.1f}g (high)" if best_totals['Protein'] > 30 else f"  • Protein: {best_totals['Protein']:.1f}g")
    print(f"  ✓ Complex carbs: {best_totals['Complex_carbs']:.1f}g (high)" if best_totals['Complex_carbs'] > 80 else f"  • Complex carbs: {best_totals['Complex_carbs']:.1f}g")
    print(f"  ✓ Unsaturated fat: {best_totals['Unsat_fat']:.1f}g" if best_totals['Unsat_fat'] > 5 else f"  • Unsaturated fat: {best_totals['Unsat_fat']:.1f}g")
    print(f"  ✓ Saturated fat: {best_totals['Sat_fat']:.1f}g (low)" if best_totals['Sat_fat'] < 5 else f"  ⚠ Saturated fat: {best_totals['Sat_fat']:.1f}g")
    print(f"  ✓ Simple carbs: {best_totals['Simple_carbs']:.1f}g (low)" if best_totals['Simple_carbs'] < 15 else f"  ⚠ Simple carbs: {best_totals['Simple_carbs']:.1f}g")
    print(f"  • Vitamins B&C: {best_totals['VitB']:.1f} + {best_totals['VitC']:.1f}")
    print(f"  • Sodium: {best_totals['Sodium']:.1f}mg {'(low)' if best_totals['Sodium'] < 200 else ''}")
    print(f"  • Fiber: {best_totals['Fiber']:.1f}g")
    
    print(f"\nFitness: {best.fitness.values[0]:.2f}")
    
    # Calorie range check
    if 500 <= best_cal_from_macros <= 800:
        print(f"✓ Calories within target range (500-800 kcal)")
    else:
        print(f"⚠ Calories outside target range: {best_cal_from_macros:.0f} kcal (target: 500-800)")
    
    print("="*60)
    
    return meal_items, best_totals, best, log

# ---------------------------
# Run (random each execution; no fixed seed)
# ---------------------------
if __name__ == "__main__":
    meal_items, totals, individual, log = evolve_and_report()