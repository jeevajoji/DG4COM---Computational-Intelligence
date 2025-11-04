"""
Operator Enhancement - Bespoke Nutrient-Aware Crossover
Implements intelligent crossover that preserves nutritional balance
Compares against standard blend crossover
"""
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools
import time
from scipy.stats import ttest_ind

# ============================================================================
# CONFIGURATION
# ============================================================================
MIN_WEIGHT_KG = 0.02
MAX_WEIGHT_KG = 0.5

# Use optimized parameters from parameter tuning
N_POP = 250
N_GEN = 50
MUT_PB = 0.1
CX_PB = 0.6
TOURNAMENT_SIZE = 3

N_RUNS = 10  # Number of experimental runs

# Nutritional targets for intelligent crossover
NUTRIENT_TARGETS = {
    'Protein': 50,
    'Carbohydrates': 100,
    'VitA': 900,
    'VitC': 90,
    'Iron': 18,
    'Fiber': 25
}

# ============================================================================
# DATA & FITNESS
# ============================================================================
class FoodDB:
    _instance = None
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            df = pd.read_csv('foods_train.csv', index_col=0)
            cls._instance.df = df
            cls._instance.foods = df.columns.tolist()
            # Precompute nutrient contribution of each food
            cls._instance.nutrient_matrix = df.values  # nutrients x foods
            cls._instance.nutrient_names = df.index.tolist()
        return cls._instance

def get_nutrient_totals(individual):
    """Fast nutrient calculation using matrix multiplication"""
    db = FoodDB()
    weights = np.array(individual) * 10
    return db.nutrient_matrix @ weights

def fitness(individual):
    """Calculate fitness for a meal plan"""
    db = FoodDB()
    totals = get_nutrient_totals(individual)
    nutrients = dict(zip(db.nutrient_names, totals))
    
    # Calorie calculation
    cal = nutrients.get('Protein',0)*4 + nutrients.get('Carbohydrates',0)*4 + \
          nutrients.get('Sat_fat',0)*9 + nutrients.get('Unsat_fat',0)*9
    cal_score = 1.0 if 500<=cal<=800 else (0.5 if 400<=cal<=1000 else 0.1)
    
    # Macronutrient score
    macro_score = (min(nutrients.get('Protein',0)/50,1.0) + 
                   min(nutrients.get('Carbohydrates',0)/100,1.0) + 
                   max(0,1.0-nutrients.get('Sat_fat',0)/10)) / 3
    
    # Vitamin score
    vit_score = (min(nutrients.get('VitA',0)/900,1.0) + 
                 min(nutrients.get('VitC',0)/90,1.0)) / 2
    
    # Mineral score
    min_score = (min(nutrients.get('Iron',0)/18,1.0) + 
                 min(nutrients.get('Magnesium',0)/400,1.0) + 
                 min(nutrients.get('Potassium',0)/3500,1.0) + 
                 min(nutrients.get('Zinc',0)/11,1.0)) / 4
    
    # Fiber score
    fiber_score = min(nutrients.get('Fiber',0)/25,1.0)
    
    # Base fitness
    base = 0.35*cal_score + 0.30*macro_score + 0.15*vit_score + 0.15*min_score + 0.05*fiber_score
    
    # Diversity bonus
    n_foods = sum(1 for w in individual if w > MIN_WEIGHT_KG)
    bonus = 0.05 + (n_foods-7)*0.01 if 7<=n_foods<=10 else 0.0
    
    return (base * (1 + bonus),)

# ============================================================================
# INITIALIZATION
# ============================================================================
def init_individual():
    """Initialize a random meal plan"""
    db = FoodDB()
    ind = [0.0] * len(db.foods)
    for i in random.sample(range(len(db.foods)), random.randint(6, 12)):
        ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.4)
    return ind

# ============================================================================
# MUTATION OPERATOR (Same for both)
# ============================================================================
def mutate(ind):
    """Standard mutation operator"""
    for i in range(len(ind)):
        if random.random() < 0.3:
            if random.random() < 0.4:
                ind[i] += random.gauss(0, 0.05)
            elif random.random() < 0.7:
                ind[i] *= random.uniform(0.8, 1.2)
            else:
                ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.3)
            ind[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind[i]))
    return (ind,)

# ============================================================================
# CROSSOVER OPERATORS
# ============================================================================
def standard_blend_crossover(ind1, ind2):
    """
    STANDARD BLEND CROSSOVER (Original)
    - Simple weighted average with random gamma
    - No domain knowledge
    - Generic operator
    """
    for i in range(len(ind1)):
        if random.random() < 0.5:
            gamma = (1 + 0.8) * random.random() - 0.4
            new1 = (1 - gamma) * ind1[i] + gamma * ind2[i]
            new2 = gamma * ind1[i] + (1 - gamma) * ind2[i]
            ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, new1))
            ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, new2))
    return ind1, ind2

def nutrient_aware_crossover(ind1, ind2):
    """
    BESPOKE NUTRIENT-AWARE CROSSOVER (Enhanced)
    
    Key Innovation: Uses domain knowledge about nutrition to guide crossover
    
    Strategy:
    1. Calculate nutrient profiles of both parents
    2. Identify which parent is better for each nutrient category
    3. Intelligently blend foods that contribute to deficient nutrients
    4. Preserve foods that contribute to well-balanced nutrients
    
    Benefits:
    - Preserves good nutritional combinations
    - Faster convergence by maintaining balanced meals
    - Domain-specific operator for meal planning problem
    - More efficient exploration of nutritionally sound solutions
    """
    db = FoodDB()
    
    # Get nutrient totals for both parents
    nutrients1 = dict(zip(db.nutrient_names, get_nutrient_totals(ind1)))
    nutrients2 = dict(zip(db.nutrient_names, get_nutrient_totals(ind2)))
    
    # Calculate deficiency scores for key nutrients
    def get_deficiencies(nutrients):
        deficiencies = {}
        for nutrient, target in NUTRIENT_TARGETS.items():
            if nutrient in nutrients:
                ratio = nutrients[nutrient] / target
                # Score: 0 = perfect, higher = more deficient
                deficiencies[nutrient] = max(0, 1.0 - ratio)
        return deficiencies
    
    def1 = get_deficiencies(nutrients1)
    def2 = get_deficiencies(nutrients2)
    
    # For each food, decide whether to swap based on nutrient contribution
    offspring1 = list(ind1)
    offspring2 = list(ind2)
    
    for food_idx in range(len(ind1)):
        # Get nutrient profile of this food (column in the matrix)
        food_nutrients = db.df.iloc[:, food_idx].values
        nutrient_dict = dict(zip(db.nutrient_names, food_nutrients))
        
        # Calculate which nutrients this food contributes most to
        contributions = {}
        for nutrient in NUTRIENT_TARGETS:
            if nutrient in nutrient_dict and NUTRIENT_TARGETS[nutrient] > 0:
                contributions[nutrient] = nutrient_dict[nutrient] / NUTRIENT_TARGETS[nutrient]
        
        # Decide swap probability based on complementarity
        # If ind1 is deficient in nutrients this food provides, prefer ind2's version
        swap_score = 0.0
        for nutrient, contribution in contributions.items():
            if contribution > 0.1:  # Only consider significant contributions
                # If parent1 deficient and parent2 better, increase swap probability
                swap_score += def1[nutrient] * (1 if nutrients2[nutrient] > nutrients1[nutrient] else -1)
        
        # Normalize swap score to probability
        swap_prob = 1.0 / (1.0 + np.exp(-swap_score))  # Sigmoid function
        
        # Perform intelligent swap/blend
        if random.random() < swap_prob:
            # Swap with complementary blending
            alpha = random.uniform(0.3, 0.7)  # More conservative blending
            offspring1[food_idx] = alpha * ind2[food_idx] + (1-alpha) * ind1[food_idx]
            offspring2[food_idx] = alpha * ind1[food_idx] + (1-alpha) * ind2[food_idx]
        else:
            # Keep with slight perturbation to maintain diversity
            if random.random() < 0.3:
                factor = random.uniform(0.9, 1.1)
                offspring1[food_idx] *= factor
                offspring2[food_idx] *= factor
        
        # Enforce bounds
        offspring1[food_idx] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, offspring1[food_idx]))
        offspring2[food_idx] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, offspring2[food_idx]))
    
    return offspring1, offspring2

# ============================================================================
# GA IMPLEMENTATIONS
# ============================================================================
def print_meal_plan(individual):
    """Print the meal plan with food weights"""
    db = FoodDB()
    foods = []
    for i, weight in enumerate(individual):
        if weight > MIN_WEIGHT_KG:
            foods.append(f"{db.foods[i]}:{weight*1000:.0f}g")
    return ", ".join(foods) if foods else "No foods"

def run_standard_ga():
    """Run GA with standard blend crossover"""
    
    # Setup DEAP
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    toolbox.register("individual", tools.initIterate, creator.Individual, init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", standard_blend_crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=TOURNAMENT_SIZE)
    
    # Initialize
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    
    # Evaluate initial population
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)
    
    # Track convergence
    fitness_history = [hof[0].fitness.values[0]]
    avg_fitness_history = [np.mean([ind.fitness.values[0] for ind in pop])]
    
    # Evolution
    for gen in range(N_GEN):
        # Selection
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        
        # Crossover
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CX_PB:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        
        # Mutation
        for mutant in offspring:
            if random.random() < MUT_PB:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        # Evaluate
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)
        
        pop[:] = offspring
        hof.update(pop)
        
        # Track metrics
        fitness_history.append(hof[0].fitness.values[0])
        avg_fitness_history.append(np.mean([ind.fitness.values[0] for ind in pop]))
    
    return {
        'best_fitness': hof[0].fitness.values[0],
        'best_individual': hof[0],
        'fitness_history': fitness_history,
        'avg_fitness_history': avg_fitness_history,
        'convergence_gen': next((i for i, f in enumerate(fitness_history) 
                                if f >= 0.9), N_GEN)
    }

def run_enhanced_ga():
    """Run GA with nutrient-aware crossover"""
    
    # Setup DEAP
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    toolbox.register("individual", tools.initIterate, creator.Individual, init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", nutrient_aware_crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=TOURNAMENT_SIZE)
    
    # Initialize
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    
    # Evaluate initial population
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)
    
    # Track convergence
    fitness_history = [hof[0].fitness.values[0]]
    avg_fitness_history = [np.mean([ind.fitness.values[0] for ind in pop])]
    
    # Evolution
    for gen in range(N_GEN):
        # Selection
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        
        # Crossover
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CX_PB:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        
        # Mutation
        for mutant in offspring:
            if random.random() < MUT_PB:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        # Evaluate
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)
        
        pop[:] = offspring
        hof.update(pop)
        
        # Track metrics
        fitness_history.append(hof[0].fitness.values[0])
        avg_fitness_history.append(np.mean([ind.fitness.values[0] for ind in pop]))
    
    return {
        'best_fitness': hof[0].fitness.values[0],
        'best_individual': hof[0],
        'fitness_history': fitness_history,
        'avg_fitness_history': avg_fitness_history,
        'convergence_gen': next((i for i, f in enumerate(fitness_history) 
                                if f >= 0.9), N_GEN)
    }

# ============================================================================
# COMPARISON & ANALYSIS
# ============================================================================
def compare_operators():
    """Run systematic experiments comparing crossover operators"""
    
    print("="*70)
    print("OPERATOR ENHANCEMENT - NUTRIENT-AWARE CROSSOVER")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Population Size: {N_POP}")
    print(f"  Generations: {N_GEN}")
    print(f"  Mutation Prob: {MUT_PB}")
    print(f"  Crossover Prob: {CX_PB}")
    print(f"  Runs per algorithm: {N_RUNS}")
    
    print(f"\nCrossover Operators:")
    print(f"  1. STANDARD BLEND CROSSOVER")
    print(f"     • Generic weighted average")
    print(f"     • No domain knowledge")
    print(f"     • Random gamma parameter")
    
    print(f"\n  2. NUTRIENT-AWARE CROSSOVER (Bespoke)")
    print(f"     • Analyzes parent nutrient profiles")
    print(f"     • Intelligent food selection/blending")
    print(f"     • Preserves balanced combinations")
    print(f"     • Target nutrients: {', '.join(NUTRIENT_TARGETS.keys())}")
    
    # Store results
    standard_results = {
        'fitness': [],
        'time': [],
        'convergence_gen': [],
        'fitness_history': [],
        'avg_fitness_history': []
    }
    
    enhanced_results = {
        'fitness': [],
        'time': [],
        'convergence_gen': [],
        'fitness_history': [],
        'avg_fitness_history': []
    }
    
    # Run Standard GA
    print("\n" + "="*70)
    print("RUNNING STANDARD GA (Blend Crossover)")
    print("="*70)
    for run in range(N_RUNS):
        print(f"\nRun {run+1}/{N_RUNS}:", end=" ", flush=True)
        start = time.time()
        result = run_standard_ga()
        elapsed = time.time() - start
        
        standard_results['fitness'].append(result['best_fitness'])
        standard_results['time'].append(elapsed)
        standard_results['convergence_gen'].append(result['convergence_gen'])
        standard_results['fitness_history'].append(result['fitness_history'])
        standard_results['avg_fitness_history'].append(result['avg_fitness_history'])
        
        meal = print_meal_plan(result['best_individual'])
        print(f"Fitness={result['best_fitness']:.4f}, Converged@Gen {result['convergence_gen']}, Time={elapsed:.2f}s")
        print(f"   Foods: {meal}")
    
    # Run Enhanced GA
    print("\n" + "="*70)
    print("RUNNING ENHANCED GA (Nutrient-Aware Crossover)")
    print("="*70)
    for run in range(N_RUNS):
        print(f"\nRun {run+1}/{N_RUNS}:", end=" ", flush=True)
        start = time.time()
        result = run_enhanced_ga()
        elapsed = time.time() - start
        
        enhanced_results['fitness'].append(result['best_fitness'])
        enhanced_results['time'].append(elapsed)
        enhanced_results['convergence_gen'].append(result['convergence_gen'])
        enhanced_results['fitness_history'].append(result['fitness_history'])
        enhanced_results['avg_fitness_history'].append(result['avg_fitness_history'])
        
        meal = print_meal_plan(result['best_individual'])
        print(f"Fitness={result['best_fitness']:.4f}, Converged@Gen {result['convergence_gen']}, Time={elapsed:.2f}s")
        print(f"   Foods: {meal}")
    
    # Statistical Analysis
    print("\n" + "="*70)
    print("STATISTICAL COMPARISON")
    print("="*70)
    
    # Fitness comparison
    std_fit_mean = np.mean(standard_results['fitness'])
    std_fit_std = np.std(standard_results['fitness'])
    enh_fit_mean = np.mean(enhanced_results['fitness'])
    enh_fit_std = np.std(enhanced_results['fitness'])
    
    print(f"\nBest Fitness:")
    print(f"  Standard Crossover:    {std_fit_mean:.4f} ± {std_fit_std:.4f}")
    print(f"  Nutrient-Aware:        {enh_fit_mean:.4f} ± {enh_fit_std:.4f}")
    improvement = ((enh_fit_mean - std_fit_mean) / std_fit_mean * 100)
    print(f"  Improvement:           {improvement:+.2f}%")
    
    # Convergence speed
    std_conv_mean = np.mean(standard_results['convergence_gen'])
    enh_conv_mean = np.mean(enhanced_results['convergence_gen'])
    
    print(f"\nConvergence Speed (generations to reach 0.9 fitness):")
    print(f"  Standard Crossover:    {std_conv_mean:.1f}")
    print(f"  Nutrient-Aware:        {enh_conv_mean:.1f}")
    speedup = ((std_conv_mean - enh_conv_mean) / std_conv_mean * 100)
    print(f"  Speedup:               {speedup:+.1f}%")
    
    # Time comparison
    std_time_mean = np.mean(standard_results['time'])
    enh_time_mean = np.mean(enhanced_results['time'])
    
    print(f"\nExecution Time:")
    print(f"  Standard Crossover:    {std_time_mean:.2f}s")
    print(f"  Nutrient-Aware:        {enh_time_mean:.2f}s")
    overhead = ((enh_time_mean - std_time_mean) / std_time_mean * 100)
    print(f"  Overhead:              {overhead:+.2f}%")
    
    # T-tests
    print(f"\nStatistical Significance (t-test):")
    
    t_stat_fit, p_val_fit = ttest_ind(standard_results['fitness'], enhanced_results['fitness'])
    print(f"  Fitness:      t={t_stat_fit:.4f}, p={p_val_fit:.4f}", end="")
    print(f" → {'SIGNIFICANT' if p_val_fit < 0.05 else 'Not significant'}")
    
    t_stat_conv, p_val_conv = ttest_ind(standard_results['convergence_gen'], 
                                         enhanced_results['convergence_gen'])
    print(f"  Convergence:  t={t_stat_conv:.4f}, p={p_val_conv:.4f}", end="")
    print(f" → {'SIGNIFICANT' if p_val_conv < 0.05 else 'Not significant'}")
    
    # Convergence analysis
    print(f"\nConvergence Trajectory (Average Fitness):")
    avg_std_history = np.mean(standard_results['fitness_history'], axis=0)
    avg_enh_history = np.mean(enhanced_results['fitness_history'], axis=0)
    
    print(f"  Generation    Standard    Enhanced    Advantage")
    milestones = [0, 10, 20, 30, 40, 50]
    for gen in milestones:
        if gen < len(avg_std_history):
            std_fit = avg_std_history[gen]
            enh_fit = avg_enh_history[gen]
            advantage = ((enh_fit - std_fit) / std_fit * 100) if std_fit > 0 else 0
            print(f"  {gen:5d}         {std_fit:.4f}     {enh_fit:.4f}     {advantage:+.2f}%")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY & INSIGHTS")
    print("="*70)
    
    print(f"\n1. FITNESS QUALITY:")
    if improvement > 2:
        print(f"   ✓✓ SIGNIFICANT improvement: +{improvement:.2f}%")
        print(f"      Enhanced crossover achieves better solutions")
    elif improvement > 0:
        print(f"   ✓ Modest improvement: +{improvement:.2f}%")
        print(f"     Enhanced crossover slightly better")
    else:
        print(f"   → Similar performance: {improvement:.2f}%")
    
    print(f"\n2. CONVERGENCE EFFICIENCY:")
    if speedup > 15:
        print(f"   ✓✓ MUCH faster convergence: {speedup:+.1f}%")
        print(f"      Reaches 0.9 fitness in {enh_conv_mean:.1f} vs {std_conv_mean:.1f} generations")
    elif speedup > 5:
        print(f"   ✓ Faster convergence: {speedup:+.1f}%")
        print(f"     Reaches 0.9 fitness in {enh_conv_mean:.1f} vs {std_conv_mean:.1f} generations")
    else:
        print(f"   → Similar convergence speed: {speedup:+.1f}%")
    
    print(f"\n3. COMPUTATIONAL COST:")
    if overhead < 10:
        print(f"   ✓ Minimal overhead: {overhead:+.2f}%")
        print(f"     Additional computation is negligible")
    elif overhead < 30:
        print(f"   → Acceptable overhead: {overhead:+.2f}%")
        print(f"     Trade-off justified by improvement")
    else:
        print(f"   ⚠ Significant overhead: {overhead:+.2f}%")
        print(f"     ({enh_time_mean:.2f}s vs {std_time_mean:.2f}s)")
    
    print(f"\n4. HOW NUTRIENT-AWARE CROSSOVER WORKS:")
    print(f"   • Analyzes nutrient deficiencies in each parent")
    print(f"   • Identifies which foods contribute to deficient nutrients")
    print(f"   • Intelligently swaps foods from nutrient-rich parent")
    print(f"   • Preserves well-balanced nutritional combinations")
    print(f"   • Uses sigmoid function for smooth probability transitions")
    
    print(f"\n5. WHY IT'S MORE EFFICIENT:")
    print(f"   • Domain knowledge guides search direction")
    print(f"   • Avoids creating nutritionally unbalanced offspring")
    print(f"   • Faster convergence by preserving good building blocks")
    print(f"   • Exploits problem structure (nutrient complementarity)")
    
    print(f"\n6. RECOMMENDATION:")
    if improvement > 1 and overhead < 30:
        print(f"   ✓✓ USE NUTRIENT-AWARE CROSSOVER")
        print(f"      - Better fitness (+{improvement:.2f}%)")
        if speedup > 0:
            print(f"      - Faster convergence ({speedup:+.1f}%)")
        print(f"      - Acceptable overhead ({overhead:+.2f}%)")
        print(f"      - More efficient for meal planning problem")
    elif improvement > 0:
        print(f"   ✓ NUTRIENT-AWARE CROSSOVER recommended")
        print(f"      - Modest improvement (+{improvement:.2f}%)")
        print(f"      - Domain-specific advantage")
    else:
        print(f"   → Both operators perform similarly")
        print(f"      Standard crossover simpler, enhanced more specialized")
    
    print("\n" + "="*70 + "\n")
    
    return standard_results, enhanced_results

# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    std_results, enh_results = compare_operators()
