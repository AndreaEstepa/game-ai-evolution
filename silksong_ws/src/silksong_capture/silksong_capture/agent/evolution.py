import math

import numpy as np


class GeneticAlgorithm:
    def __init__(
        self,
        gene_count,
        population_size=10,
        elite_count=2,
        tournament_size=3,
        mutation_probability=0.1,
        mutation_sigma=0.15,
        seed=1,
        initial_population=None,
    ):
        """
        Inicializa una poblacion reproducible de genomas de valores reales
        """
        if gene_count <= 0:
            raise ValueError("gene_count debe ser mayor que 0")
        if population_size < 2:
            raise ValueError("population_size debe ser al menos 2")
        if not 1 <= elite_count < population_size:
            raise ValueError("elite_count no es valido")
        if not 1 <= tournament_size <= population_size:
            raise ValueError("tournament_size fuera de rango")
        if not 0.0 <= mutation_probability <= 1.0:
            raise ValueError("mutation_probability debe estar entre 0 y 1")
        if mutation_sigma < 0.0 or not math.isfinite(mutation_sigma):
            raise ValueError("mutation_sigma debe ser finito y no negativo")

        self.gene_count = gene_count
        self.population_size = population_size
        self.elite_count = elite_count
        self.tournament_size = tournament_size
        self.mutation_probability = mutation_probability
        self.mutation_sigma = mutation_sigma

        self._random = np.random.default_rng(seed)

        #cada fila de population es un individuo formado porpesos dela red.
        if initial_population is None:
            self.population = self._random.normal(
                0.0,
                0.5,
                size=(population_size, gene_count),
            )
        else:
            population = np.asarray(initial_population, dtype=np.float64)
            if population.shape != (population_size, gene_count):
                raise ValueError(
                    "initial_population debe coincidir con population_size "
                    "y gene_count"
                )
            if not np.all(np.isfinite(population)):
                raise ValueError("initial_population debe contener valores finitos")
            self.population = population.copy()

        self.fitnesses = [None] * self.population_size
        self.generation = 0
        self.individual_index = 0
        self.best_fitness = None
        self.best_genome = None
        self.best_generation = None
        self.best_individual_index = None

    @property
    def current_genome(self):
        """
        devuelcve una copia del genoma del individuo activo
        """
        return self.population[self.individual_index].copy()

    def submit_fitness(self, fitness):
        """
        Puntua al individuo activo. basicamente devuelve True cuando se avanza una generacion
        """
        try:
            score = float(fitness)
        except (TypeError, ValueError) as error:
            raise ValueError("fitness debe ser numerico") from error

        if not math.isfinite(score):
            raise ValueError("fitness debe ser finito")

        if self.fitnesses[self.individual_index] is not None:
            raise RuntimeError("El individuo activo ya tiene una puntuacion")

        self.fitnesses[self.individual_index] = score

        if self.best_fitness is None or score > self.best_fitness:
            self.best_fitness = score
            self.best_genome = self.current_genome
            self.best_generation = self.generation
            self.best_individual_index = self.individual_index

        if self.individual_index + 1 < self.population_size:
            self.individual_index += 1
            return False

        self._advance_generation()
        return True

    def state_dict(self):
        return {
            "schema_version": 1,
            "config": {
                "gene_count": self.gene_count,
                "population_size": self.population_size,
                "elite_count": self.elite_count,
                "tournament_size": self.tournament_size,
                "mutation_probability": self.mutation_probability,
                "mutation_sigma": self.mutation_sigma,
            },
            "population": self.population.tolist(),
            "fitnesses": self.fitnesses.copy(),
            "generation": self.generation,
            "individual_index": self.individual_index,
            "best_fitness": self.best_fitness,
            "best_genome": (
                None if self.best_genome is None else self.best_genome.tolist()
            ),
            "best_generation": self.best_generation,
            "best_individual_index": self.best_individual_index,
            "rng_state": self._random.bit_generator.state,
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get("schema_version") != 1:
            raise ValueError("Versión de estado evolutivo incompatible")

        expected_config = {
            "gene_count": self.gene_count,
            "population_size": self.population_size,
            "elite_count": self.elite_count,
            "tournament_size": self.tournament_size,
            "mutation_probability": self.mutation_probability,
            "mutation_sigma": self.mutation_sigma,
        }
        if state.get("config") != expected_config:
            raise ValueError("La configuración del algoritmo no coincide con el checkpoint")

        population = np.asarray(state.get("population"), dtype=np.float64)
        if population.shape != (self.population_size, self.gene_count):
            raise ValueError("La forma de la población del checkpoint no es válida")
        if not np.all(np.isfinite(population)):
            raise ValueError("La población del checkpoint debe contener valores finitos")

        fitnesses = state.get("fitnesses")
        if not isinstance(fitnesses, list) or len(fitnesses) != self.population_size:
            raise ValueError("Las puntuaciones del checkpoint no son válidas")
        for fitness in fitnesses:
            if fitness is not None and (
                not isinstance(fitness, (int, float))
                or isinstance(fitness, bool)
                or not math.isfinite(fitness)
            ):
                raise ValueError("Las puntuaciones del checkpoint deben ser finitas")

        generation = state.get("generation")
        individual_index = state.get("individual_index")
        if (
            not isinstance(generation, int)
            or isinstance(generation, bool)
            or generation < 0
        ):
            raise ValueError("La generación del checkpoint no es válida")
        if (
            not isinstance(individual_index, int)
            or isinstance(individual_index, bool)
            or not 0 <= individual_index < self.population_size
        ):
            raise ValueError("El individuo activo del checkpoint no es válido")
        if any(value is None for value in fitnesses[:individual_index]):
            raise ValueError("El checkpoint tiene puntuaciones incompletas anteriores")
        if any(value is not None for value in fitnesses[individual_index:]):
            raise ValueError("El checkpoint tiene puntuaciones posteriores al individuo activo")

        best_fitness = state.get("best_fitness")
        best_genome_value = state.get("best_genome")
        if best_fitness is None:
            if (
                best_genome_value is not None
                or state.get("best_generation") is not None
                or state.get("best_individual_index") is not None
            ):
                raise ValueError("El checkpoint no puede tener genoma sin mejor puntuación")
            best_genome = None
        else:
            if (
                not isinstance(best_fitness, (int, float))
                or isinstance(best_fitness, bool)
                or not math.isfinite(best_fitness)
            ):
                raise ValueError("La mejor puntuación del checkpoint no es válida")
            best_genome = np.asarray(best_genome_value, dtype=np.float64)
            if best_genome.shape != (self.gene_count,) or not np.all(
                np.isfinite(best_genome)
            ):
                raise ValueError("El mejor genoma del checkpoint no es válido")
            best_generation = state.get("best_generation")
            best_individual_index = state.get("best_individual_index")
            if (
                not isinstance(best_generation, int)
                or isinstance(best_generation, bool)
                or best_generation < 0
                or not isinstance(best_individual_index, int)
                or isinstance(best_individual_index, bool)
                or not 0 <= best_individual_index < self.population_size
            ):
                raise ValueError("La procedencia del mejor genoma no es válida")

        rng = np.random.default_rng()
        try:
            rng.bit_generator.state = state["rng_state"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("El estado aleatorio del checkpoint no es válido") from error

        self.population = population.copy()
        self.fitnesses = [
            None if value is None else float(value)
            for value in fitnesses
        ]
        self.generation = generation
        self.individual_index = individual_index
        self.best_fitness = None if best_fitness is None else float(best_fitness)
        self.best_genome = None if best_genome is None else best_genome.copy()
        self.best_generation = state.get("best_generation")
        self.best_individual_index = state.get("best_individual_index")
        self._random.bit_generator.state = rng.bit_generator.state

    def _select_parent(self):
        # Elige varios individuos al azar y devuelve el que tiene mejor fitness.
        candidates = self._random.choice(
            self.population_size,
            size=self.tournament_size,
            replace=False,
        )

        best_index = candidates[0]
        for index in candidates:
            if self.fitnesses[index] > self.fitnesses[best_index]:
                best_index = index

        return self.population[best_index]

    def _advance_generation(self):
        #ordena los individuos de mejor a peor
        ranked = []
        for index in range(self.population_size):
            ranked.append((self.fitnesses[index], index))
        ranked.sort(reverse=True)

        #yyyyyy los mejores pasan directamente a la siguiente generacion.
        next_population = []
        for _, index in ranked[:self.elite_count]:
            next_population.append(self.population[index].copy())

        while len(next_population) < self.population_size:
            first_parent = self._select_parent()
            second_parent = self._select_parent()

            # Mezcla los pesos de los dos padres.
            child = []
            for gene_index in range(self.gene_count):
                if self._random.random() < 0.5:
                    child.append(first_parent[gene_index])
                else:
                    child.append(second_parent[gene_index])

            child = np.array(child)

            #cadapeso puede cambiar un poco por la mutacion.
            for gene_index in range(self.gene_count):
                if self._random.random() < self.mutation_probability:
                    change = self._random.normal(
                        0.0,
                        self.mutation_sigma,
                    )
                    child[gene_index] += change

            next_population.append(np.clip(child, -5.0, 5.0))

        self.population = np.array(next_population)
        self.fitnesses = [None] * self.population_size
        self.individual_index = 0
        self.generation += 1
