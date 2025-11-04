"""
Diversity Analysis - Fitness Sharing Enhancement
Compares original GA vs GA with Fitness Sharing diversity preservation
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

# Fitness Sharing Parameters
SHARING_RADIUS = 0.3  # Niche radius (sigma_share)
ALPHA = 1.0  # Sharing function shape parameter

N_RUNS = 10  # Number of experimental runs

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
        return cls._instance

def fitness(individual):
    """Calculate fitness for a meal plan"""
    db = FoodDB()
    weights = np.array(individual) * 10
    totals = db.df.values @ weights
    nutrients = dict(zip(db.df.index, totals))
    
    # Calorie calculation
    cal = nutrients.get('Protein',0)*4 + nutrients.get('Carbohydrates',0)*4 + \
          nutrients.get('Sat_fat',0)*9 + nutrients.get('Unsat_fat',0)*9
    cal_score = 1.0 if 500<=cal<=800 else (0.5 if 400<=cal<=1000 else 0.1)
    
    # Macronutrient score
    macro_score = (min(nutrients.get('Protein',0)/50,1.0) + 
                   min(nutrients.get('Carbohydrates',0)/100,1.0) + 
                   max(0,1.0-nutrients.get('Sat_fat',0)/10)) / 3
    
    # Vitamin score (only available vitamins)
    vit_score = (min(nutrients.get('VitA',0)/900,1.0) + 
                 min(nutrients.get('VitC',0)/90,1.0)) / 2
    
    # Mineral score (only available minerals)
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
# DIVERSITY METRICS
# ============================================================================
def euclidean_distance(ind1, ind2):
    """Calculate Euclidean distance between two individuals"""
    return np.sqrt(sum((a - b)**2 for a, b in zip(ind1, ind2)))

def calculate_diversity(population):
    """Calculate average pairwise distance in population"""
    if len(population) < 2:
        return 0.0
    
    distances = []
    for i in range(len(population)):
        for j in range(i+1, len(population)):
            distances.append(euclidean_distance(population[i], population[j]))
    
    return np.mean(distances) if distances else 0.0

def sharing_function(distance, sigma_share, alpha):
    """
    Calculate sharing value based on distance
    sigma_share: niche radius
    alpha: shape parameter (usually 1.0)
    """
    if distance < sigma_share:
        return 1.0 - (distance / sigma_share) ** alpha
    else:
        return 0.0

def apply_fitness_sharing(population, sigma_share=SHARING_RADIUS, alpha=ALPHA):
    """
    Apply fitness sharing to population
    Reduces fitness of individuals in crowded regions
    """
    n = len(population)
    
    # Calculate niche counts for each individual
    niche_counts = []
    for i in range(n):
        niche_count = 0.0
        for j in range(n):
            distance = euclidean_distance(population[i], population[j])
            niche_count += sharing_function(distance, sigma_share, alpha)
        niche_counts.append(niche_count)
    
    # Adjust fitness by dividing by niche count
    for i, ind in enumerate(population):
        if niche_counts[i] > 0:
            original_fitness = ind.fitness.values[0]
            shared_fitness = original_fitness / niche_counts[i]
            ind.fitness.values = (shared_fitness,)

# ============================================================================
# GA OPERATORS
# ============================================================================
def init_individual():
    """Initialize a random meal plan"""
    db = FoodDB()
    ind = [0.0] * len(db.foods)
    for i in random.sample(range(len(db.foods)), random.randint(6, 12)):
        ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.4)
    return ind

def crossover(ind1, ind2):
    """Blend crossover operator"""
    for i in range(len(ind1)):
        if random.random() < 0.5:
            gamma = (1 + 0.8) * random.random() - 0.4
            ind1[i] = (1 - gamma) * ind1[i] + gamma * ind2[i]
            ind2[i] = gamma * ind1[i] + (1 - gamma) * ind2[i]
            ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind1[i]))
            ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind2[i]))
    return ind1, ind2

def mutate(ind):
    """Mutation operator with Gaussian and uniform components"""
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
# GA IMPLEMENTATIONS
# ============================================================================
def run_original_ga():
    """Run original GA without fitness sharing"""
    
    # Setup DEAP
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    toolbox.register("individual", tools.initIterate, creator.Individual, init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=TOURNAMENT_SIZE)
    
    # Initialize
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    
    # Evaluate initial population
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)
    
    # Track diversity over generations
    diversity_history = [calculate_diversity(pop)]
    fitness_history = [hof[0].fitness.values[0]]
    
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
        
        # Evaluate invalid individuals
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)
        
        # Replace population
        pop[:] = offspring
        hof.update(pop)
        
        # Track metrics
        diversity_history.append(calculate_diversity(pop))
        fitness_history.append(hof[0].fitness.values[0])
    
    return {
        'best_fitness': hof[0].fitness.values[0],
        'diversity_history': diversity_history,
        'fitness_history': fitness_history,
        'final_diversity': diversity_history[-1]
    }

def run_fitness_sharing_ga():
    """Run GA with fitness sharing for diversity preservation"""
    
    # Setup DEAP
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    toolbox.register("individual", tools.initIterate, creator.Individual, init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=TOURNAMENT_SIZE)
    
    # Initialize
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    
    # Evaluate initial population
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    
    # Store original fitness before sharing
    original_best = max(ind.fitness.values[0] for ind in pop)
    
    # Apply fitness sharing to initial population
    apply_fitness_sharing(pop, SHARING_RADIUS, ALPHA)
    hof.update(pop)
    
    # Track diversity over generations
    diversity_history = [calculate_diversity(pop)]
    fitness_history = [original_best]
    
    # Evolution
    for gen in range(N_GEN):
        # Selection (using shared fitness)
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
        
        # Evaluate invalid individuals (original fitness)
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)
        
        # Store best original fitness before sharing
        original_best = max(ind.fitness.values[0] for ind in offspring)
        
        # Apply fitness sharing
        apply_fitness_sharing(offspring, SHARING_RADIUS, ALPHA)
        
        # Replace population
        pop[:] = offspring
        
        # Track metrics (using original fitness for comparison)
        diversity_history.append(calculate_diversity(pop))
        fitness_history.append(original_best)
    
    # Final evaluation without sharing to get true best
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)
    
    return {
        'best_fitness': hof[0].fitness.values[0],
        'diversity_history': diversity_history,
        'fitness_history': fitness_history,
        'final_diversity': diversity_history[-1]
    }

# ============================================================================
# COMPARISON & ANALYSIS
# ============================================================================
def compare_algorithms():
    """Run both algorithms multiple times and compare results"""
    
    print("="*70)
    print("DIVERSITY ANALYSIS - FITNESS SHARING")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Population Size: {N_POP}")
    print(f"  Generations: {N_GEN}")
    print(f"  Mutation Prob: {MUT_PB}")
    print(f"  Crossover Prob: {CX_PB}")
    print(f"  Runs per algorithm: {N_RUNS}")
    print(f"\nFitness Sharing Parameters:")
    print(f"  Sharing Radius (σ_share): {SHARING_RADIUS}")
    print(f"  Shape Parameter (α): {ALPHA}")
    
    # Store results
    original_results = {
        'fitness': [],
        'diversity': [],
        'time': [],
        'diversity_history': [],
        'fitness_history': []
    }
    
    sharing_results = {
        'fitness': [],
        'diversity': [],
        'time': [],
        'diversity_history': [],
        'fitness_history': []
    }
    
    # Run Original GA
    print("\n" + "="*70)
    print("RUNNING ORIGINAL GA (No Diversity Preservation)")
    print("="*70)
    for run in range(N_RUNS):
        print(f"\nRun {run+1}/{N_RUNS}:", end=" ", flush=True)
        start = time.time()
        result = run_original_ga()
        elapsed = time.time() - start
        
        original_results['fitness'].append(result['best_fitness'])
        original_results['diversity'].append(result['final_diversity'])
        original_results['time'].append(elapsed)
        original_results['diversity_history'].append(result['diversity_history'])
        original_results['fitness_history'].append(result['fitness_history'])
        
        print(f"Fitness={result['best_fitness']:.4f}, Diversity={result['final_diversity']:.4f}, Time={elapsed:.2f}s")
    
    # Run Fitness Sharing GA
    print("\n" + "="*70)
    print("RUNNING FITNESS SHARING GA (Diversity Preservation)")
    print("="*70)
    for run in range(N_RUNS):
        print(f"\nRun {run+1}/{N_RUNS}:", end=" ", flush=True)
        start = time.time()
        result = run_fitness_sharing_ga()
        elapsed = time.time() - start
        
        sharing_results['fitness'].append(result['best_fitness'])
        sharing_results['diversity'].append(result['final_diversity'])
        sharing_results['time'].append(elapsed)
        sharing_results['diversity_history'].append(result['diversity_history'])
        sharing_results['fitness_history'].append(result['fitness_history'])
        
        print(f"Fitness={result['best_fitness']:.4f}, Diversity={result['final_diversity']:.4f}, Time={elapsed:.2f}s")
    
    # Statistical Analysis
    print("\n" + "="*70)
    print("STATISTICAL COMPARISON")
    print("="*70)
    
    # Fitness comparison
    orig_fit_mean = np.mean(original_results['fitness'])
    orig_fit_std = np.std(original_results['fitness'])
    shar_fit_mean = np.mean(sharing_results['fitness'])
    shar_fit_std = np.std(sharing_results['fitness'])
    
    print(f"\nBest Fitness:")
    print(f"  Original GA:       {orig_fit_mean:.4f} ± {orig_fit_std:.4f}")
    print(f"  Fitness Sharing:   {shar_fit_mean:.4f} ± {shar_fit_std:.4f}")
    print(f"  Difference:        {((shar_fit_mean-orig_fit_mean)/orig_fit_mean*100):+.2f}%")
    
    # Diversity comparison
    orig_div_mean = np.mean(original_results['diversity'])
    orig_div_std = np.std(original_results['diversity'])
    shar_div_mean = np.mean(sharing_results['diversity'])
    shar_div_std = np.std(sharing_results['diversity'])
    
    print(f"\nFinal Diversity:")
    print(f"  Original GA:       {orig_div_mean:.4f} ± {orig_div_std:.4f}")
    print(f"  Fitness Sharing:   {shar_div_mean:.4f} ± {shar_div_std:.4f}")
    print(f"  Improvement:       {((shar_div_mean-orig_div_mean)/orig_div_mean*100):+.2f}%")
    
    # Time comparison
    orig_time_mean = np.mean(original_results['time'])
    shar_time_mean = np.mean(sharing_results['time'])
    
    print(f"\nExecution Time:")
    print(f"  Original GA:       {orig_time_mean:.2f}s")
    print(f"  Fitness Sharing:   {shar_time_mean:.2f}s")
    print(f"  Overhead:          {((shar_time_mean-orig_time_mean)/orig_time_mean*100):+.2f}%")
    
    # T-tests
    print(f"\nStatistical Significance (t-test):")
    
    t_stat_fit, p_val_fit = ttest_ind(original_results['fitness'], sharing_results['fitness'])
    print(f"  Fitness:    t={t_stat_fit:.4f}, p={p_val_fit:.4f}", end="")
    print(f" → {'SIGNIFICANT' if p_val_fit < 0.05 else 'Not significant'}")
    
    t_stat_div, p_val_div = ttest_ind(original_results['diversity'], sharing_results['diversity'])
    print(f"  Diversity:  t={t_stat_div:.4f}, p={p_val_div:.4f}", end="")
    print(f" → {'SIGNIFICANT' if p_val_div < 0.05 else 'Not significant'}")
    
    # Diversity over generations
    print(f"\nDiversity Over Generations (Average):")
    avg_orig_div_history = np.mean(original_results['diversity_history'], axis=0)
    avg_shar_div_history = np.mean(sharing_results['diversity_history'], axis=0)
    
    print(f"  Generation    Original    Sharing    Improvement")
    milestones = [0, N_GEN//4, N_GEN//2, 3*N_GEN//4, N_GEN]
    for gen in milestones:
        if gen < len(avg_orig_div_history):
            orig_div = avg_orig_div_history[gen]
            shar_div = avg_shar_div_history[gen]
            improvement = ((shar_div - orig_div) / orig_div * 100) if orig_div > 0 else 0
            print(f"  {gen:5d}         {orig_div:.4f}     {shar_div:.4f}     {improvement:+.1f}%")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY & INSIGHTS")
    print("="*70)
    
    print(f"\n1. FITNESS QUALITY:")
    if abs((shar_fit_mean - orig_fit_mean) / orig_fit_mean) < 0.02:
        print(f"   ✓ Fitness Sharing maintains comparable fitness quality")
        print(f"     ({shar_fit_mean:.4f} vs {orig_fit_mean:.4f}, {abs((shar_fit_mean-orig_fit_mean)/orig_fit_mean*100):.1f}% difference)")
    elif shar_fit_mean > orig_fit_mean:
        print(f"   ✓ Fitness Sharing achieves BETTER fitness!")
        print(f"     ({shar_fit_mean:.4f} vs {orig_fit_mean:.4f}, +{(shar_fit_mean-orig_fit_mean)/orig_fit_mean*100:.1f}%)")
    else:
        print(f"   ⚠ Fitness Sharing has slightly lower fitness")
        print(f"     ({shar_fit_mean:.4f} vs {orig_fit_mean:.4f}, {(shar_fit_mean-orig_fit_mean)/orig_fit_mean*100:.1f}%)")
    
    print(f"\n2. DIVERSITY PRESERVATION:")
    improvement = ((shar_div_mean - orig_div_mean) / orig_div_mean * 100)
    if improvement > 10:
        print(f"   ✓✓ SIGNIFICANT diversity improvement: +{improvement:.1f}%")
        print(f"      Final diversity: {shar_div_mean:.4f} vs {orig_div_mean:.4f}")
    elif improvement > 0:
        print(f"   ✓ Diversity improved: +{improvement:.1f}%")
        print(f"     Final diversity: {shar_div_mean:.4f} vs {orig_div_mean:.4f}")
    else:
        print(f"   ✗ No diversity improvement observed")
    
    print(f"\n3. COMPUTATIONAL COST:")
    overhead = ((shar_time_mean - orig_time_mean) / orig_time_mean * 100)
    if overhead < 20:
        print(f"   ✓ Acceptable overhead: +{overhead:.1f}%")
    else:
        print(f"   ⚠ Significant overhead: +{overhead:.1f}%")
    print(f"     ({shar_time_mean:.2f}s vs {orig_time_mean:.2f}s)")
    
    print(f"\n4. DIVERSITY MECHANISM:")
    print(f"   • Fitness sharing penalizes crowded regions")
    print(f"   • Sharing radius σ={SHARING_RADIUS} defines niche size")
    print(f"   • Maintains diverse solutions across search space")
    print(f"   • Prevents premature convergence to single optimum")
    
    print(f"\n5. RECOMMENDATION:")
    if improvement > 10 and abs((shar_fit_mean - orig_fit_mean) / orig_fit_mean) < 0.05:
        print(f"   ✓✓ USE FITNESS SHARING")
        print(f"      - Significantly better diversity (+{improvement:.1f}%)")
        print(f"      - Maintains fitness quality")
        print(f"      - Better exploration of solution space")
    elif improvement > 5:
        print(f"   ✓ FITNESS SHARING recommended for diversity-critical applications")
        print(f"      - Improved diversity (+{improvement:.1f}%)")
        print(f"      - Useful when multiple good solutions needed")
    else:
        print(f"   → Original GA sufficient for single best solution")
        print(f"      - Faster execution")
        print(f"      - Simpler implementation")
    
    print("\n" + "="*70 + "\n")
    
    return original_results, sharing_results

# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    orig_results, shar_results = compare_algorithms()
