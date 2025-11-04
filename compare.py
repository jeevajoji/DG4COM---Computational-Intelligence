"""
GA vs PSO Comparison - Simplified Version
Runs both algorithms, compares efficiency, and performs Welch's t-test.
"""
import time
import random
import numpy as np
import pandas as pd
from scipy import stats
from deap import base, creator, tools

# ============================================================================
# CONFIGURATION
# ============================================================================
N_RUNS = 5
N_POP = 150
N_GEN = 150
CX_PB = 0.7
MUT_PB = 0.3
PSO_PARTICLES = 30
PSO_ITERATIONS = 150
MIN_WEIGHT_KG = 0.02
MAX_WEIGHT_KG = 0.5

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

def get_db():
    return FoodDB()

def fitness(individual):
    db = get_db()
    weights = np.array(individual) * 10  # kg to 100g units
    totals = db.df.values @ weights
    nutrients = dict(zip(db.df.index, totals))
    
    # Calories
    cal = nutrients.get('Protein',0)*4 + nutrients.get('Carbohydrates',0)*4 + \
          nutrients.get('Sat_fat',0)*9 + nutrients.get('Unsat_fat',0)*9
    cal_score = 1.0 if 500<=cal<=800 else (0.5 if 400<=cal<=1000 else 0.1)
    
    # Macros
    macro_score = (min(nutrients.get('Protein',0)/50,1.0) + 
                   min(nutrients.get('Carbohydrates',0)/100,1.0) + 
                   max(0,1.0-nutrients.get('Sat_fat',0)/10)) / 3
    
    # Vitamins
    vit_score = (min(nutrients.get('VitA',0)/900,1.0) + 
                 min(nutrients.get('VitC',0)/90,1.0)) / 2
    
    # Minerals
    min_score = (min(nutrients.get('Iron',0)/18,1.0) + 
                 min(nutrients.get('Magnesium',0)/400,1.0) + 
                 min(nutrients.get('Potassium',0)/3500,1.0) + 
                 min(nutrients.get('Zinc',0)/11,1.0)) / 4
    
    # Fiber
    fiber_score = min(nutrients.get('Fiber',0)/25,1.0)
    
    # Combined
    base = 0.35*cal_score + 0.30*macro_score + 0.15*vit_score + 0.15*min_score + 0.05*fiber_score
    
    # Diversity bonus
    n_foods = sum(1 for w in individual if w > MIN_WEIGHT_KG)
    bonus = 0.05 + (n_foods-7)*0.01 if 7<=n_foods<=10 else 0.0
    
    return (base * (1 + bonus),)

# ============================================================================
# GENETIC ALGORITHM
# ============================================================================
def run_ga():
    if hasattr(creator, "FitnessMax"): del creator.FitnessMax
    if hasattr(creator, "Individual"): del creator.Individual
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)
    
    toolbox = base.Toolbox()
    
    def init_ind():
        db = get_db()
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
    
    pop = toolbox.population(n=N_POP)
    hof = tools.HallOfFame(1)
    
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    
    for gen in range(N_GEN):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < CX_PB:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values
        
        for mutant in offspring:
            if random.random() < MUT_PB:
                toolbox.mutate(mutant)
                del mutant.fitness.values
        
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)
        
        pop[:] = offspring
        hof.update(pop)
    
    return hof[0].fitness.values[0]

# ============================================================================
# PARTICLE SWARM OPTIMIZATION
# ============================================================================
class Particle:
    def __init__(self, n_foods):
        self.pos = np.zeros(n_foods)
        for i in random.sample(range(n_foods), random.randint(6,12)):
            self.pos[i] = random.uniform(0.02, MAX_WEIGHT_KG*0.5)
        self.vel = np.random.uniform(-0.1, 0.1, n_foods)
        self.best_pos = self.pos.copy()
        self.best_fit = float('-inf')
        self.fit = float('-inf')
    
    def evaluate(self):
        self.fit = fitness(self.pos.tolist())[0]
        if self.fit > self.best_fit:
            self.best_fit = self.fit
            self.best_pos = self.pos.copy()
    
    def update(self, gbest_pos, w=0.7, c1=1.5, c2=1.5):
        r1, r2 = np.random.random(len(self.pos)), np.random.random(len(self.pos))
        self.vel = w*self.vel + c1*r1*(self.best_pos-self.pos) + c2*r2*(gbest_pos-self.pos)
        self.vel = np.clip(self.vel, -0.2, 0.2)
        self.pos = np.clip(self.pos + self.vel, MIN_WEIGHT_KG, MAX_WEIGHT_KG)

def run_pso():
    db = get_db()
    particles = [Particle(len(db.foods)) for _ in range(PSO_PARTICLES)]
    gbest_pos = None
    gbest_fit = float('-inf')
    
    for p in particles:
        p.evaluate()
        if p.fit > gbest_fit:
            gbest_fit = p.fit
            gbest_pos = p.pos.copy()
    
    for _ in range(PSO_ITERATIONS):
        for p in particles:
            p.update(gbest_pos)
            p.evaluate()
            if p.fit > gbest_fit:
                gbest_fit = p.fit
                gbest_pos = p.pos.copy()
    
    return gbest_fit

# ============================================================================
# COMPARISON
# ============================================================================
if __name__ == "__main__":
    print("\n" + "="*70)
    print("GA vs PSO COMPARISON")
    print("="*70)
    
    print(f"\nRunning {N_RUNS} experiments per algorithm...")
    
    # Run GA
    print(f"\nGA ({N_POP} pop, {N_GEN} gen):", end=" ", flush=True)
    ga_fitness = []
    ga_times = []
    for i in range(N_RUNS):
        start = time.time()
        fit = run_ga()
        elapsed = time.time() - start
        ga_fitness.append(fit)
        ga_times.append(elapsed)
        print(f"{fit:.4f}", end=" ", flush=True)
    
    # Run PSO
    print(f"\n\nPSO ({PSO_PARTICLES} particles, {PSO_ITERATIONS} iter):", end=" ", flush=True)
    pso_fitness = []
    pso_times = []
    for i in range(N_RUNS):
        start = time.time()
        fit = run_pso()
        elapsed = time.time() - start
        pso_fitness.append(fit)
        pso_times.append(elapsed)
        print(f"{fit:.4f}", end=" ", flush=True)
    
    # Statistics
    print("\n\n" + "="*70)
    print("RESULTS")
    print("="*70)
    
    print(f"\n{'Metric':<20} {'GA':>15} {'PSO':>15} {'Difference':>15}")
    print("-"*70)
    print(f"{'Mean Fitness':<20} {np.mean(ga_fitness):>15.4f} {np.mean(pso_fitness):>15.4f} {np.mean(ga_fitness)-np.mean(pso_fitness):>+15.4f}")
    print(f"{'Std Dev':<20} {np.std(ga_fitness):>15.4f} {np.std(pso_fitness):>15.4f}")
    print(f"{'Best':<20} {np.max(ga_fitness):>15.4f} {np.max(pso_fitness):>15.4f}")
    print(f"{'Worst':<20} {np.min(ga_fitness):>15.4f} {np.min(pso_fitness):>15.4f}")
    print(f"{'Mean Time (s)':<20} {np.mean(ga_times):>15.2f} {np.mean(pso_times):>15.2f}")
    print(f"{'Speed Ratio':<20} {'':<15} {'':<15} {f'PSO {np.mean(ga_times)/np.mean(pso_times):.1f}x faster':>15}")
    
    # Welch's t-test
    print("\n" + "="*70)
    print("WELCH'S T-TEST")
    print("="*70)
    
    t_stat, p_val = stats.ttest_ind(ga_fitness, pso_fitness, equal_var=False)
    pooled_std = np.sqrt((np.var(ga_fitness, ddof=1) + np.var(pso_fitness, ddof=1)) / 2)
    cohens_d = (np.mean(ga_fitness) - np.mean(pso_fitness)) / pooled_std
    
    print(f"\nt-statistic: {t_stat:>10.4f}")
    print(f"p-value:     {p_val:>10.6f}")
    print(f"Cohen's d:   {cohens_d:>10.4f}", end="")
    
    if abs(cohens_d) < 0.2: print(" (negligible)")
    elif abs(cohens_d) < 0.5: print(" (small)")
    elif abs(cohens_d) < 0.8: print(" (medium)")
    else: print(" (large)")
    
    if p_val < 0.001:
        print(f"\nResult: HIGHLY SIGNIFICANT (p < 0.001) ***")
    elif p_val < 0.01:
        print(f"\nResult: VERY SIGNIFICANT (p < 0.01) **")
    elif p_val < 0.05:
        print(f"\nResult: SIGNIFICANT (p < 0.05) *")
    else:
        print(f"\nResult: NOT SIGNIFICANT (p ≥ 0.05)")
    
    # Conclusion
    print("\n" + "="*70)
    print("CONCLUSION")
    print("="*70)
    
    if p_val < 0.05:
        if np.mean(ga_fitness) > np.mean(pso_fitness):
            print(f"\n✓ GA significantly BETTER than PSO")
            print(f"  Fitness advantage: {(np.mean(ga_fitness)-np.mean(pso_fitness))/np.mean(pso_fitness)*100:+.1f}%")
            print(f"  Trade-off: {np.mean(ga_times)/np.mean(pso_times):.1f}x slower")
        else:
            print(f"\n✓ PSO significantly BETTER than GA")
            print(f"  Fitness advantage: {(np.mean(pso_fitness)-np.mean(ga_fitness))/np.mean(ga_fitness)*100:+.1f}%")
            print(f"  AND {np.mean(ga_times)/np.mean(pso_times):.1f}x faster!")
    else:
        print(f"\n≈ No significant difference in fitness")
        print(f"  Choose based on speed: PSO {np.mean(ga_times)/np.mean(pso_times):.1f}x faster")
    
    print("\n" + "="*70 + "\n")
