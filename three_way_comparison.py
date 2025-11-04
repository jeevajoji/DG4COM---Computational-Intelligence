"""
Three-Way Algorithm Comparison: GA vs PSO vs Firefly Algorithm
Compares Genetic Algorithm, Particle Swarm Optimization, and Firefly Algorithm
"""
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools
import time
from scipy.stats import f_oneway, ttest_ind

# ============================================================================
# CONFIGURATION
# ============================================================================
MIN_WEIGHT_KG = 0.02
MAX_WEIGHT_KG = 0.5

# Algorithm parameters
N_POP = 150
N_GEN = 150
N_RUNS = 5

# GA Parameters
GA_MUT_PB = 0.3
GA_CX_PB = 0.7
TOURNAMENT_SIZE = 3

# PSO Parameters
PSO_N_PARTICLES = 30
PSO_N_ITERATIONS = 150
PSO_W = 0.7  # Inertia weight
PSO_C1 = 1.5  # Cognitive coefficient
PSO_C2 = 1.5  # Social coefficient

# Firefly Algorithm Parameters
FA_N_FIREFLIES = 30
FA_N_ITERATIONS = 150
FA_ALPHA = 0.2  # Randomization parameter
FA_BETA0 = 1.0  # Attractiveness at distance 0
FA_GAMMA = 1.0  # Light absorption coefficient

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
    
    return base * (1 + bonus)

# ============================================================================
# GENETIC ALGORITHM
# ============================================================================
def run_ga():
    """Run Genetic Algorithm"""
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    def init_individual():
        db = FoodDB()
        ind = [0.0] * len(db.foods)
        for i in random.sample(range(len(db.foods)), random.randint(6, 12)):
            ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.4)
        return ind
    
    def crossover(ind1, ind2):
        for i in range(len(ind1)):
            if random.random() < 0.5:
                gamma = (1 + 0.8) * random.random() - 0.4
                ind1[i] = (1 - gamma) * ind1[i] + gamma * ind2[i]
                ind2[i] = gamma * ind1[i] + (1 - gamma) * ind2[i]
                ind1[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind1[i]))
                ind2[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind2[i]))
        return ind1, ind2
    
    def mutate(ind):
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
    
    toolbox.register("individual", tools.initIterate, creator.Individual, init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=TOURNAMENT_SIZE)
    
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    
    for ind in pop:
        ind.fitness.values = (toolbox.evaluate(ind),)
    hof.update(pop)
    
    for gen in range(N_GEN):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < GA_CX_PB:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        
        for mutant in offspring:
            if random.random() < GA_MUT_PB:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = (toolbox.evaluate(ind),)
        
        pop[:] = offspring
        hof.update(pop)
    
    return hof[0].fitness.values[0]

# ============================================================================
# PARTICLE SWARM OPTIMIZATION
# ============================================================================
class Particle:
    def __init__(self, n_dims):
        # Initialize like GA: sparse solution with 6-12 foods
        self.position = np.zeros(n_dims)
        n_foods = random.randint(6, 12)
        indices = random.sample(range(n_dims), n_foods)
        for i in indices:
            self.position[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.4)
        self.velocity = np.random.uniform(-0.01, 0.01, n_dims)
        self.best_position = self.position.copy()
        self.best_fitness = -float('inf')
        self.fitness = -float('inf')

def run_pso():
    """Run Particle Swarm Optimization"""
    db = FoodDB()
    n_dims = len(db.foods)
    
    # Initialize swarm
    swarm = [Particle(n_dims) for _ in range(PSO_N_PARTICLES)]
    global_best_position = None
    global_best_fitness = -float('inf')
    
    # Evaluate initial positions
    for particle in swarm:
        particle.fitness = fitness(particle.position.tolist())
        if particle.fitness > particle.best_fitness:
            particle.best_fitness = particle.fitness
            particle.best_position = particle.position.copy()
        if particle.fitness > global_best_fitness:
            global_best_fitness = particle.fitness
            global_best_position = particle.position.copy()
    
    # PSO iterations
    for iteration in range(PSO_N_ITERATIONS):
        for particle in swarm:
            # Update velocity
            r1, r2 = random.random(), random.random()
            cognitive = PSO_C1 * r1 * (particle.best_position - particle.position)
            social = PSO_C2 * r2 * (global_best_position - particle.position)
            particle.velocity = PSO_W * particle.velocity + cognitive + social
            
            # Update position
            particle.position += particle.velocity
            particle.position = np.clip(particle.position, MIN_WEIGHT_KG, MAX_WEIGHT_KG)
            
            # Evaluate
            particle.fitness = fitness(particle.position.tolist())
            
            # Update bests
            if particle.fitness > particle.best_fitness:
                particle.best_fitness = particle.fitness
                particle.best_position = particle.position.copy()
            if particle.fitness > global_best_fitness:
                global_best_fitness = particle.fitness
                global_best_position = particle.position.copy()
    
    return global_best_fitness

# ============================================================================
# FIREFLY ALGORITHM
# ============================================================================
class Firefly:
    """
    Firefly Algorithm Implementation
    
    Based on Yang (2008) "Nature-Inspired Metaheuristic Algorithms"
    
    Key Concepts:
    1. Fireflies are attracted to brighter fireflies
    2. Brightness is proportional to fitness
    3. Attractiveness decreases with distance (light absorption)
    4. Random movement if no brighter firefly nearby
    
    Movement equation:
    x_i = x_i + β₀ * e^(-γ*r²) * (x_j - x_i) + α * (rand - 0.5)
    
    where:
    - β₀: attractiveness at r=0
    - γ: light absorption coefficient
    - α: randomization parameter
    - r: Euclidean distance between fireflies
    """
    def __init__(self, n_dims):
        # Initialize like GA: sparse solution with 6-12 foods
        self.position = np.zeros(n_dims)
        n_foods = random.randint(6, 12)
        indices = random.sample(range(n_dims), n_foods)
        for i in indices:
            self.position[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG * 0.4)
        self.brightness = -float('inf')  # Will be set to fitness

def euclidean_distance(pos1, pos2):
    """Calculate Euclidean distance between two positions"""
    return np.sqrt(np.sum((pos1 - pos2) ** 2))

def run_firefly():
    """
    Run Firefly Algorithm
    
    Firefly Algorithm is inspired by the flashing behavior of fireflies.
    Each firefly is attracted to brighter fireflies (better fitness).
    
    Advantages:
    - Natural diversity maintenance (multiple local optima)
    - Self-organizing behavior
    - Automatic subdivision into subgroups
    
    Parameters:
    - alpha: controls randomization (exploration vs exploitation)
    - beta0: base attractiveness
    - gamma: controls interaction range (larger = more local search)
    """
    db = FoodDB()
    n_dims = len(db.foods)
    
    # Initialize fireflies
    fireflies = [Firefly(n_dims) for _ in range(FA_N_FIREFLIES)]
    
    # Evaluate initial brightness (fitness)
    for firefly in fireflies:
        firefly.brightness = fitness(firefly.position.tolist())
    
    best_firefly = max(fireflies, key=lambda f: f.brightness)
    best_fitness = best_firefly.brightness
    
    # Firefly algorithm iterations
    for iteration in range(FA_N_ITERATIONS):
        # Sort fireflies by brightness (descending)
        fireflies.sort(key=lambda f: f.brightness, reverse=True)
        
        # Move each firefly towards brighter ones
        for i in range(len(fireflies)):
            for j in range(len(fireflies)):
                if fireflies[j].brightness > fireflies[i].brightness:
                    # Calculate distance
                    r = euclidean_distance(fireflies[i].position, fireflies[j].position)
                    
                    # Calculate attractiveness (decreases with distance)
                    beta = FA_BETA0 * np.exp(-FA_GAMMA * r ** 2)
                    
                    # Move towards brighter firefly
                    # x_i = x_i + beta * (x_j - x_i) + alpha * (rand - 0.5)
                    attraction = beta * (fireflies[j].position - fireflies[i].position)
                    randomization = FA_ALPHA * (np.random.rand(n_dims) - 0.5)
                    
                    fireflies[i].position += attraction + randomization
                    
                    # Enforce bounds
                    fireflies[i].position = np.clip(fireflies[i].position, 
                                                    MIN_WEIGHT_KG, MAX_WEIGHT_KG)
                    
                    # Evaluate new position
                    fireflies[i].brightness = fitness(fireflies[i].position.tolist())
                    
                    # Update global best
                    if fireflies[i].brightness > best_fitness:
                        best_fitness = fireflies[i].brightness
                        best_firefly = fireflies[i]
        
        # Decrease randomization over time (optional cooling)
        # FA_ALPHA *= 0.97  # Uncomment for adaptive alpha
    
    return best_fitness

# ============================================================================
# COMPARISON & ANALYSIS
# ============================================================================
def compare_three_algorithms():
    """Compare GA, PSO, and Firefly Algorithm"""
    
    print("="*70)
    print("THREE-WAY ALGORITHM COMPARISON")
    print("="*70)
    print(f"\nAlgorithms:")
    print(f"  1. Genetic Algorithm (GA)")
    print(f"     • Population: {N_POP}, Generations: {N_GEN}")
    print(f"     • Crossover: {GA_CX_PB}, Mutation: {GA_MUT_PB}")
    
    print(f"\n  2. Particle Swarm Optimization (PSO)")
    print(f"     • Particles: {PSO_N_PARTICLES}, Iterations: {PSO_N_ITERATIONS}")
    print(f"     • Inertia: {PSO_W}, Cognitive: {PSO_C1}, Social: {PSO_C2}")
    
    print(f"\n  3. Firefly Algorithm (FA)")
    print(f"     • Fireflies: {FA_N_FIREFLIES}, Iterations: {FA_N_ITERATIONS}")
    print(f"     • Alpha: {FA_ALPHA}, Beta0: {FA_BETA0}, Gamma: {FA_GAMMA}")
    print(f"     • Bio-inspired by firefly flashing behavior")
    
    print(f"\nExperimental Setup:")
    print(f"  • Runs per algorithm: {N_RUNS}")
    print(f"  • Fitness metric: Multi-objective meal quality")
    
    # Store results
    ga_results = {'fitness': [], 'time': []}
    pso_results = {'fitness': [], 'time': []}
    fa_results = {'fitness': [], 'time': []}
    
    # Run GA
    print("\n" + "="*70)
    print("RUNNING GENETIC ALGORITHM (GA)")
    print("="*70)
    for run in range(N_RUNS):
        print(f"Run {run+1}/{N_RUNS}:", end=" ", flush=True)
        start = time.time()
        fit = run_ga()
        elapsed = time.time() - start
        ga_results['fitness'].append(fit)
        ga_results['time'].append(elapsed)
        print(f"Fitness={fit:.4f}, Time={elapsed:.2f}s")
    
    # Run PSO
    print("\n" + "="*70)
    print("RUNNING PARTICLE SWARM OPTIMIZATION (PSO)")
    print("="*70)
    for run in range(N_RUNS):
        print(f"Run {run+1}/{N_RUNS}:", end=" ", flush=True)
        start = time.time()
        fit = run_pso()
        elapsed = time.time() - start
        pso_results['fitness'].append(fit)
        pso_results['time'].append(elapsed)
        print(f"Fitness={fit:.4f}, Time={elapsed:.2f}s")
    
    # Run Firefly
    print("\n" + "="*70)
    print("RUNNING FIREFLY ALGORITHM (FA)")
    print("="*70)
    for run in range(N_RUNS):
        print(f"Run {run+1}/{N_RUNS}:", end=" ", flush=True)
        start = time.time()
        fit = run_firefly()
        elapsed = time.time() - start
        fa_results['fitness'].append(fit)
        fa_results['time'].append(elapsed)
        print(f"Fitness={fit:.4f}, Time={elapsed:.2f}s")
    
    # Statistical Analysis
    print("\n" + "="*70)
    print("STATISTICAL COMPARISON")
    print("="*70)
    
    # Calculate statistics
    ga_mean = np.mean(ga_results['fitness'])
    ga_std = np.std(ga_results['fitness'])
    ga_best = max(ga_results['fitness'])
    ga_worst = min(ga_results['fitness'])
    ga_time = np.mean(ga_results['time'])
    
    pso_mean = np.mean(pso_results['fitness'])
    pso_std = np.std(pso_results['fitness'])
    pso_best = max(pso_results['fitness'])
    pso_worst = min(pso_results['fitness'])
    pso_time = np.mean(pso_results['time'])
    
    fa_mean = np.mean(fa_results['fitness'])
    fa_std = np.std(fa_results['fitness'])
    fa_best = max(fa_results['fitness'])
    fa_worst = min(fa_results['fitness'])
    fa_time = np.mean(fa_results['time'])
    
    print(f"\nFitness Quality:")
    print(f"  Algorithm    Mean±Std         Best      Worst")
    print(f"  GA           {ga_mean:.4f}±{ga_std:.4f}   {ga_best:.4f}   {ga_worst:.4f}")
    print(f"  PSO          {pso_mean:.4f}±{pso_std:.4f}   {pso_best:.4f}   {pso_worst:.4f}")
    print(f"  Firefly      {fa_mean:.4f}±{fa_std:.4f}   {fa_best:.4f}   {fa_worst:.4f}")
    
    print(f"\nExecution Time (seconds):")
    print(f"  GA:       {ga_time:.2f}s")
    print(f"  PSO:      {pso_time:.2f}s")
    print(f"  Firefly:  {fa_time:.2f}s")
    
    # ANOVA test
    print(f"\nStatistical Significance (ANOVA):")
    f_stat, p_value = f_oneway(ga_results['fitness'], 
                                pso_results['fitness'], 
                                fa_results['fitness'])
    print(f"  F-statistic: {f_stat:.4f}")
    print(f"  p-value: {p_value:.4f}")
    print(f"  Result: {'SIGNIFICANT differences exist' if p_value < 0.05 else 'No significant differences'}")
    
    # Pairwise t-tests
    print(f"\nPairwise Comparisons (t-tests):")
    
    t_ga_pso, p_ga_pso = ttest_ind(ga_results['fitness'], pso_results['fitness'])
    print(f"  GA vs PSO:      t={t_ga_pso:.4f}, p={p_ga_pso:.4f}", end="")
    print(f" → {'SIGNIFICANT' if p_ga_pso < 0.05 else 'Not significant'}")
    
    t_ga_fa, p_ga_fa = ttest_ind(ga_results['fitness'], fa_results['fitness'])
    print(f"  GA vs Firefly:  t={t_ga_fa:.4f}, p={p_ga_fa:.4f}", end="")
    print(f" → {'SIGNIFICANT' if p_ga_fa < 0.05 else 'Not significant'}")
    
    t_pso_fa, p_pso_fa = ttest_ind(pso_results['fitness'], fa_results['fitness'])
    print(f"  PSO vs Firefly: t={t_pso_fa:.4f}, p={p_pso_fa:.4f}", end="")
    print(f" → {'SIGNIFICANT' if p_pso_fa < 0.05 else 'Not significant'}")
    
    # Rankings
    print(f"\nPerformance Rankings:")
    rankings = [
        ('GA', ga_mean, ga_time),
        ('PSO', pso_mean, pso_time),
        ('Firefly', fa_mean, fa_time)
    ]
    
    print(f"\n  By Fitness Quality:")
    for rank, (name, fit, _) in enumerate(sorted(rankings, key=lambda x: x[1], reverse=True), 1):
        print(f"    {rank}. {name:8s} ({fit:.4f})")
    
    print(f"\n  By Speed (fastest first):")
    for rank, (name, _, time_val) in enumerate(sorted(rankings, key=lambda x: x[2]), 1):
        print(f"    {rank}. {name:8s} ({time_val:.2f}s)")
    
    # Summary
    print("\n" + "="*70)
    print("ALGORITHM CHARACTERISTICS & INSIGHTS")
    print("="*70)
    
    print(f"\n1. GENETIC ALGORITHM (GA):")
    print(f"   • Mechanism: Evolution through selection, crossover, mutation")
    print(f"   • Strengths: Robust, well-established, good exploration")
    print(f"   • Fitness: {ga_mean:.4f} ± {ga_std:.4f}")
    print(f"   • Speed: {ga_time:.2f}s")
    
    print(f"\n2. PARTICLE SWARM OPTIMIZATION (PSO):")
    print(f"   • Mechanism: Social learning, particles follow best solutions")
    print(f"   • Strengths: Fast convergence, simple implementation")
    print(f"   • Fitness: {pso_mean:.4f} ± {pso_std:.4f}")
    print(f"   • Speed: {pso_time:.2f}s")
    
    print(f"\n3. FIREFLY ALGORITHM (FA):")
    print(f"   • Mechanism: Attraction to brighter fireflies (better fitness)")
    print(f"   • Strengths: Natural diversity, multiple optima discovery")
    print(f"   • Light absorption: Controls interaction range")
    print(f"   • Attractiveness: β = β₀ * e^(-γ*r²)")
    print(f"   • Fitness: {fa_mean:.4f} ± {fa_std:.4f}")
    print(f"   • Speed: {fa_time:.2f}s")
    
    print(f"\n4. COMPARATIVE INSIGHTS:")
    
    # Determine winner
    best_algo = max(rankings, key=lambda x: x[1])
    fastest_algo = min(rankings, key=lambda x: x[2])
    
    print(f"\n   Best Fitness: {best_algo[0]} ({best_algo[1]:.4f})")
    print(f"   Fastest: {fastest_algo[0]} ({fastest_algo[2]:.2f}s)")
    
    if best_algo[0] == fastest_algo[0]:
        print(f"\n   ✓✓ {best_algo[0]} dominates: BEST fitness AND fastest!")
    else:
        print(f"\n   → Trade-off: {best_algo[0]} for quality, {fastest_algo[0]} for speed")
    
    # Convergence behavior
    print(f"\n5. CONVERGENCE BEHAVIOR:")
    print(f"   • GA: Population-based, gradual improvement through generations")
    print(f"   • PSO: Swarm intelligence, fast initial convergence")
    print(f"   • Firefly: Attraction-based, natural clustering around optima")
    
    print(f"\n6. RECOMMENDATION:")
    if p_value >= 0.05:
        print(f"   → No statistically significant differences (p={p_value:.4f})")
        print(f"   → Choose based on speed: {fastest_algo[0]}")
    else:
        print(f"   ✓ Significant differences exist (p={p_value:.4f})")
        if abs(best_algo[1] - rankings[1][1]) / best_algo[1] < 0.02:
            print(f"   → Similar quality, choose fastest: {fastest_algo[0]}")
        else:
            print(f"   → Choose {best_algo[0]} for {((best_algo[1]-rankings[1][1])/rankings[1][1]*100):.1f}% better fitness")
    
    print("\n" + "="*70 + "\n")
    
    return ga_results, pso_results, fa_results

# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    ga_res, pso_res, fa_res = compare_three_algorithms()
