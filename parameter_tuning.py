"""
Parameter Management - Systematic GA Parameter Tuning
Tunes: population size, generations, mutation prob, crossover prob, elitism
"""
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools

# ============================================================================
# CONFIGURATION
# ============================================================================
MIN_WEIGHT_KG = 0.02
MAX_WEIGHT_KG = 0.5
N_RUNS = 10  # Runs per parameter value
ELITISM_RUNS = 2  # Fewer runs for elitism (as per pseudocode)

# Parameter ranges to test
POP_SIZES = [50, 100, 150, 200, 250]
GENERATIONS = [50, 100, 150, 200, 250]
MUTATION_PROBS = [0.1, 0.2, 0.3, 0.4, 0.5]
CROSSOVER_PROBS = [0.5, 0.6, 0.7, 0.8, 0.9]
ELITISM_OPTIONS = [0, 1]  # 0=no elitism, 1=elitism

# Default parameters (will be updated as we find best values)
BEST_PARAMS = {
    'pop_size': 150,
    'n_gen': 150,
    'mut_prob': 0.3,
    'cx_prob': 0.7,
    'elitism': 1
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
        return cls._instance

def fitness(individual):
    db = FoodDB()
    weights = np.array(individual) * 10
    totals = db.df.values @ weights
    nutrients = dict(zip(db.df.index, totals))
    
    cal = nutrients.get('Protein',0)*4 + nutrients.get('Carbohydrates',0)*4 + \
          nutrients.get('Sat_fat',0)*9 + nutrients.get('Unsat_fat',0)*9
    cal_score = 1.0 if 500<=cal<=800 else (0.5 if 400<=cal<=1000 else 0.1)
    
    macro_score = (min(nutrients.get('Protein',0)/50,1.0) + 
                   min(nutrients.get('Carbohydrates',0)/100,1.0) + 
                   max(0,1.0-nutrients.get('Sat_fat',0)/10)) / 3
    
    vit_score = (min(nutrients.get('VitA',0)/900,1.0) + 
                 min(nutrients.get('VitC',0)/90,1.0)) / 2
    
    min_score = (min(nutrients.get('Iron',0)/18,1.0) + 
                 min(nutrients.get('Magnesium',0)/400,1.0) + 
                 min(nutrients.get('Potassium',0)/3500,1.0) + 
                 min(nutrients.get('Zinc',0)/11,1.0)) / 4
    
    fiber_score = min(nutrients.get('Fiber',0)/25,1.0)
    
    base = 0.35*cal_score + 0.30*macro_score + 0.15*vit_score + 0.15*min_score + 0.05*fiber_score
    
    n_foods = sum(1 for w in individual if w > MIN_WEIGHT_KG)
    bonus = 0.05 + (n_foods-7)*0.01 if 7<=n_foods<=10 else 0.0
    
    return (base * (1 + bonus),)

# ============================================================================
# GA IMPLEMENTATION
# ============================================================================
def run_meal_planner(pop_size, n_gen, mut_prob, cx_prob, elitism):
    """Run GA with specified parameters and return best fitness"""
    
    # Setup DEAP
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    def init_ind():
        db = FoodDB()
        ind = [0.0] * len(db.foods)
        for i in random.sample(range(len(db.foods)), random.randint(6,12)):
            ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG*0.4)
        return ind
    
    def crossover(ind1, ind2):
        for i in range(len(ind1)):
            if random.random() < 0.5:
                gamma = (1+0.8)*random.random()-0.4
                ind1[i] = (1-gamma)*ind1[i] + gamma*ind2[i]
                ind2[i] = gamma*ind1[i] + (1-gamma)*ind2[i]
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
                    ind[i] = random.uniform(MIN_WEIGHT_KG, MAX_WEIGHT_KG*0.3)
                ind[i] = max(MIN_WEIGHT_KG, min(MAX_WEIGHT_KG, ind[i]))
        return (ind,)
    
    toolbox.register("individual", tools.initIterate, creator.Individual, init_ind)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", crossover)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selTournament, tournsize=3)
    
    # Initialize population
    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)
    
    # Evaluate initial population
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)
    
    # Evolution
    for gen in range(n_gen):
        # Selection
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        
        # Crossover
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < cx_prob:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        
        # Mutation
        for mutant in offspring:
            if random.random() < mut_prob:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        # Evaluate invalid individuals
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)
        
        # Replace population
        if elitism == 1:
            # Elitism: keep best individual
            worst_idx = offspring.index(min(offspring, key=lambda x: x.fitness.values[0]))
            offspring[worst_idx] = toolbox.clone(hof[0])
        
        pop[:] = offspring
        hof.update(pop)
    
    return hof[0].fitness.values[0]

# ============================================================================
# PARAMETER TUNING
# ============================================================================
def tune_parameters():
    """Systematic parameter tuning following pseudocode"""
    
    print("="*70)
    print("PARAMETER MANAGEMENT - SYSTEMATIC GA TUNING")
    print("="*70)
    print(f"\nTuning strategy: Sequential parameter optimization")
    print(f"Runs per parameter value: {N_RUNS}")
    print(f"Elitism runs: {ELITISM_RUNS}")
    
    results = {}
    
    # ========================================================================
    # STEP 1: Tune Population Size
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 1: TUNING POPULATION SIZE")
    print("="*70)
    print(f"Testing values: {POP_SIZES}")
    print(f"Fixed: gen={BEST_PARAMS['n_gen']}, mut={BEST_PARAMS['mut_prob']}, "
          f"cx={BEST_PARAMS['cx_prob']}, elitism={BEST_PARAMS['elitism']}")
    
    pop_results = {}
    for pop_size in POP_SIZES:
        print(f"\nPop size {pop_size}:", end=" ", flush=True)
        fitness_vals = []
        for run in range(N_RUNS):
            fit = run_meal_planner(pop_size, BEST_PARAMS['n_gen'], 
                                  BEST_PARAMS['mut_prob'], BEST_PARAMS['cx_prob'],
                                  BEST_PARAMS['elitism'])
            fitness_vals.append(fit)
            print(f"{fit:.4f}", end=" ", flush=True)
        
        mean_fit = np.mean(fitness_vals)
        pop_results[pop_size] = {'mean': mean_fit, 'std': np.std(fitness_vals), 'all': fitness_vals}
        print(f"→ Mean: {mean_fit:.4f}")
    
    best_pop = max(pop_results.keys(), key=lambda k: pop_results[k]['mean'])
    BEST_PARAMS['pop_size'] = best_pop
    results['pop_size'] = pop_results
    
    print(f"\n✓ Best population size: {best_pop} (mean fitness: {pop_results[best_pop]['mean']:.4f})")
    
    # ========================================================================
    # STEP 2: Tune Number of Generations
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 2: TUNING NUMBER OF GENERATIONS")
    print("="*70)
    print(f"Testing values: {GENERATIONS}")
    print(f"Fixed: pop={BEST_PARAMS['pop_size']}, mut={BEST_PARAMS['mut_prob']}, "
          f"cx={BEST_PARAMS['cx_prob']}, elitism={BEST_PARAMS['elitism']}")
    
    gen_results = {}
    for n_gen in GENERATIONS:
        print(f"\nGenerations {n_gen}:", end=" ", flush=True)
        fitness_vals = []
        for run in range(N_RUNS):
            fit = run_meal_planner(BEST_PARAMS['pop_size'], n_gen,
                                  BEST_PARAMS['mut_prob'], BEST_PARAMS['cx_prob'],
                                  BEST_PARAMS['elitism'])
            fitness_vals.append(fit)
            print(f"{fit:.4f}", end=" ", flush=True)
        
        mean_fit = np.mean(fitness_vals)
        gen_results[n_gen] = {'mean': mean_fit, 'std': np.std(fitness_vals), 'all': fitness_vals}
        print(f"→ Mean: {mean_fit:.4f}")
    
    best_gen = max(gen_results.keys(), key=lambda k: gen_results[k]['mean'])
    BEST_PARAMS['n_gen'] = best_gen
    results['n_gen'] = gen_results
    
    print(f"\n✓ Best generations: {best_gen} (mean fitness: {gen_results[best_gen]['mean']:.4f})")
    
    # ========================================================================
    # STEP 3: Tune Mutation Probability
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 3: TUNING MUTATION PROBABILITY")
    print("="*70)
    print(f"Testing values: {MUTATION_PROBS}")
    print(f"Fixed: pop={BEST_PARAMS['pop_size']}, gen={BEST_PARAMS['n_gen']}, "
          f"cx={BEST_PARAMS['cx_prob']}, elitism={BEST_PARAMS['elitism']}")
    
    mut_results = {}
    for mut_prob in MUTATION_PROBS:
        print(f"\nMutation prob {mut_prob}:", end=" ", flush=True)
        fitness_vals = []
        for run in range(N_RUNS):
            fit = run_meal_planner(BEST_PARAMS['pop_size'], BEST_PARAMS['n_gen'],
                                  mut_prob, BEST_PARAMS['cx_prob'],
                                  BEST_PARAMS['elitism'])
            fitness_vals.append(fit)
            print(f"{fit:.4f}", end=" ", flush=True)
        
        mean_fit = np.mean(fitness_vals)
        mut_results[mut_prob] = {'mean': mean_fit, 'std': np.std(fitness_vals), 'all': fitness_vals}
        print(f"→ Mean: {mean_fit:.4f}")
    
    best_mut = max(mut_results.keys(), key=lambda k: mut_results[k]['mean'])
    BEST_PARAMS['mut_prob'] = best_mut
    results['mut_prob'] = mut_results
    
    print(f"\n✓ Best mutation prob: {best_mut} (mean fitness: {mut_results[best_mut]['mean']:.4f})")
    
    # ========================================================================
    # STEP 4: Tune Crossover Probability
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 4: TUNING CROSSOVER PROBABILITY")
    print("="*70)
    print(f"Testing values: {CROSSOVER_PROBS}")
    print(f"Fixed: pop={BEST_PARAMS['pop_size']}, gen={BEST_PARAMS['n_gen']}, "
          f"mut={BEST_PARAMS['mut_prob']}, elitism={BEST_PARAMS['elitism']}")
    
    cx_results = {}
    for cx_prob in CROSSOVER_PROBS:
        print(f"\nCrossover prob {cx_prob}:", end=" ", flush=True)
        fitness_vals = []
        for run in range(N_RUNS):
            fit = run_meal_planner(BEST_PARAMS['pop_size'], BEST_PARAMS['n_gen'],
                                  BEST_PARAMS['mut_prob'], cx_prob,
                                  BEST_PARAMS['elitism'])
            fitness_vals.append(fit)
            print(f"{fit:.4f}", end=" ", flush=True)
        
        mean_fit = np.mean(fitness_vals)
        cx_results[cx_prob] = {'mean': mean_fit, 'std': np.std(fitness_vals), 'all': fitness_vals}
        print(f"→ Mean: {mean_fit:.4f}")
    
    best_cx = max(cx_results.keys(), key=lambda k: cx_results[k]['mean'])
    BEST_PARAMS['cx_prob'] = best_cx
    results['cx_prob'] = cx_results
    
    print(f"\n✓ Best crossover prob: {best_cx} (mean fitness: {cx_results[best_cx]['mean']:.4f})")
    
    # ========================================================================
    # STEP 5: Tune Elitism
    # ========================================================================
    print("\n" + "="*70)
    print("STEP 5: TUNING ELITISM")
    print("="*70)
    print(f"Testing values: {ELITISM_OPTIONS} (0=no elitism, 1=elitism)")
    print(f"Fixed: pop={BEST_PARAMS['pop_size']}, gen={BEST_PARAMS['n_gen']}, "
          f"mut={BEST_PARAMS['mut_prob']}, cx={BEST_PARAMS['cx_prob']}")
    print(f"Note: Only {ELITISM_RUNS} runs per value (as per pseudocode)")
    
    elitism_results = {}
    for elitism in ELITISM_OPTIONS:
        print(f"\nElitism {elitism}:", end=" ", flush=True)
        fitness_vals = []
        for run in range(ELITISM_RUNS):
            fit = run_meal_planner(BEST_PARAMS['pop_size'], BEST_PARAMS['n_gen'],
                                  BEST_PARAMS['mut_prob'], BEST_PARAMS['cx_prob'],
                                  elitism)
            fitness_vals.append(fit)
            print(f"{fit:.4f}", end=" ", flush=True)
        
        mean_fit = np.mean(fitness_vals)
        elitism_results[elitism] = {'mean': mean_fit, 'std': np.std(fitness_vals), 'all': fitness_vals}
        print(f"→ Mean: {mean_fit:.4f}")
    
    best_elitism = max(elitism_results.keys(), key=lambda k: elitism_results[k]['mean'])
    BEST_PARAMS['elitism'] = best_elitism
    results['elitism'] = elitism_results
    
    print(f"\n✓ Best elitism: {best_elitism} (mean fitness: {elitism_results[best_elitism]['mean']:.4f})")
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print("\n" + "="*70)
    print("TUNING COMPLETE - OPTIMAL PARAMETERS")
    print("="*70)
    
    print(f"\nPopulation Size:     {BEST_PARAMS['pop_size']}")
    print(f"Number of Generations: {BEST_PARAMS['n_gen']}")
    print(f"Mutation Probability:  {BEST_PARAMS['mut_prob']}")
    print(f"Crossover Probability: {BEST_PARAMS['cx_prob']}")
    print(f"Elitism:              {BEST_PARAMS['elitism']} ({'enabled' if BEST_PARAMS['elitism']==1 else 'disabled'})")
    
    print("\n" + "="*70)
    print("DETAILED RESULTS SUMMARY")
    print("="*70)
    
    for param_name, param_results in results.items():
        print(f"\n{param_name.upper()}:")
        for value, stats in sorted(param_results.items()):
            marker = "★" if value == BEST_PARAMS[param_name] else " "
            print(f"  {marker} {value}: mean={stats['mean']:.4f}, std={stats['std']:.4f}")
    
    print("\n" + "="*70 + "\n")
    
    return BEST_PARAMS, results

# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    best_params, all_results = tune_parameters()
    
    print("Recommended configuration for meal_planner.py:")
    print(f"  N_POP = {best_params['pop_size']}")
    print(f"  N_GEN = {best_params['n_gen']}")
    print(f"  MUT_PB = {best_params['mut_prob']}")
    print(f"  CX_PB = {best_params['cx_prob']}")
    print(f"  ELITISM = {best_params['elitism']}")
    print()
