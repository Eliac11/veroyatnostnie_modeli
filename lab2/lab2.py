import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig

# чтение матрицы переходных вероятностей из файла для конкретного варианта
def read_transition_matrix(variant=41):
    with open('Lab2.Matrix.txt', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # поиск строки с нужным вариантом
    for line in lines:
        if line.strip() and not line.startswith('Variant'):
            # разбиваем по табуляциям и фильтруем пустые элементы
            parts = [part.strip() for part in line.strip().split('\t') if part.strip()]
            
            if len(parts) >= 10 and parts[0] == str(variant):
                try:
                    # извлекаем значения p_ij из строки
                    p11, p12, p13 = float(parts[1]), float(parts[2]), float(parts[3])
                    p21, p22, p23 = float(parts[4]), float(parts[5]), float(parts[6])
                    p31, p32, p33 = float(parts[7]), float(parts[8]), float(parts[9])
                    
                    matrix = np.array([
                        [p11, p12, p13],
                        [p21, p22, p23],
                        [p31, p32, p33]
                    ])
                    return matrix
                except (ValueError, IndexError) as e:
                    print(f"ошибка при парсинге строки варианта {variant}: {parts}")
                    raise e
    
    raise ValueError(f"вариант {variant} не найден в файле")

# поиск стационарного распределения
def find_stationary_distribution(P):
    # решение системы π*P = π, π1 + π2 + π3 = 1
    # π*(P - I) = 0 и π1 + π2 + π3 = 1
    
    # создаем систему уравнений
    # π1*(p11-1) + π2*p21 + π3*p31 = 0
    # π1*p12 + π2*(p22-1) + π3*p32 = 0  
    # π1 + π2 + π3 = 1
    
    A = np.zeros((3, 3))
    A[0, :] = P[0, :] - np.array([1, 0, 0])  # первое уравнение
    A[1, :] = P[1, :] - np.array([0, 1, 0])  # второе уравнение
    A[2, :] = np.ones(3)  # условие нормировки
    
    b = np.array([0, 0, 1])
    
    # используем псевдообратную матрицу для решения
    try:
        pi = np.linalg.solve(A, b)
    except:
        # если система плохо обусловлена, используем другой метод
        eigenvalues, eigenvectors = eig(P.T)
        idx = np.argmin(np.abs(eigenvalues - 1))
        pi = np.real(eigenvectors[:, idx])
        pi = pi / np.sum(pi)
    
    return pi

# моделирование цепи маркова
def simulate_markov_chain(P, initial_state, n_steps):
    states = [initial_state]
    current_state = initial_state
    
    for _ in range(n_steps):
        # переход в следующее состояние согласно вероятностям
        next_state = np.random.choice(3, p=P[current_state, :])
        states.append(next_state)
        current_state = next_state
    
    return np.array(states)

# оценка распределения на каждом шаге
def estimate_distribution(states, step_size=10):
    distributions = []
    steps = []
    
    for i in range(step_size, len(states), step_size):
        subset = states[:i]
        dist = np.bincount(subset, minlength=3) / len(subset)
        distributions.append(dist)
        steps.append(i)
    
    return np.array(steps), np.array(distributions)

# расчет времени релаксации
def calculate_relaxation_time(P, initial_dist, stationary_dist, epsilon=0.01):
    current_dist = initial_dist.copy()
    n_steps = 0
    
    while True:
        current_dist = current_dist @ P
        distance = np.linalg.norm(current_dist - stationary_dist)
        n_steps += 1
        
        if distance < epsilon or n_steps > 10000:
            break
    
    return n_steps

# основной анализ
def main():
    print("лабораторная работа 2 - стационарность цепей маркова")
    print("=" * 60)
    
    # вариант студента
    variant = 41
    print(f"вариант: {variant}")
    
    # чтение матрицы
    P = read_transition_matrix(variant)
    print("матрица переходных вероятностей P:")
    print(P)
    print()
    
    # проверка стохастичности матрицы
    row_sums = np.sum(P, axis=1)
    print("суммы строк (должны быть равны 1):", row_sums)
    print()
    
    # 1. поиск стационарного распределения
    print("1. стационарное распределение")
    pi = find_stationary_distribution(P)
    print(f"π = [{pi[0]:.4f}, {pi[1]:.4f}, {pi[2]:.4f}]")
    print(f"проверка: π*P = {pi @ P}")
    print()
    
    # 2. моделирование для трех начальных распределений
    print("2. моделирование цепи маркова")
    initial_distributions = [
        np.array([1.0, 0.0, 0.0]),  # начинаем из состояния 1
        np.array([0.0, 1.0, 0.0]),  # начинаем из состояния 2
        np.array([0.0, 0.0, 1.0])   # начинаем из состояния 3
    ]
    
    n_steps = 10000
    plt.figure(figsize=(15, 10))
    
    for idx, initial_dist in enumerate(initial_distributions):
        initial_state = np.argmax(initial_dist)
        
        print(f"начальное распределение {idx+1}: {initial_dist}")
        
        # моделирование
        states = simulate_markov_chain(P, initial_state, n_steps)
        
        # оценка распределений
        steps, distributions = estimate_distribution(states, step_size=10)
        
        # финальные оценки
        final_dist = np.bincount(states, minlength=3) / len(states)
        print(f"финальное распределение: [{final_dist[0]:.4f}, {final_dist[1]:.4f}, {final_dist[2]:.4f}]")
        print(f"разность со стационарным: {np.linalg.norm(final_dist - pi):.6f}")
        
        # построение графиков сходимости
        plt.subplot(2, 3, idx + 1)
        plt.plot(steps, distributions[:, 0], label='состояние 1', color='red')
        plt.plot(steps, distributions[:, 1], label='состояние 2', color='green')
        plt.plot(steps, distributions[:, 2], label='состояние 3', color='blue')
        plt.axhline(y=pi[0], color='red', linestyle='--', alpha=0.7)
        plt.axhline(y=pi[1], color='green', linestyle='--', alpha=0.7)
        plt.axhline(y=pi[2], color='blue', linestyle='--', alpha=0.7)
        plt.title(f'сходимость (начальное состояние {initial_state + 1})')
        plt.xlabel('шаг')
        plt.ylabel('вероятность')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # расчет расстояний от стационарного распределения
        distances = [np.linalg.norm(dist - pi) for dist in distributions]
        plt.subplot(2, 3, idx + 4)
        plt.plot(steps, distances)
        plt.title(f'расстояние до стационарного (состояние {initial_state + 1})')
        plt.xlabel('шаг')
        plt.ylabel('||P^n - π||')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        
        print()
    
    plt.tight_layout()
    plt.savefig('lab2/markov_chain_convergence.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. оценка времени релаксации
    print("3. время релаксации")
    epsilon_values = [0.1, 0.01, 0.001]
    
    for epsilon in epsilon_values:
        print(f"\nдля ε = {epsilon}:")
        for idx, initial_dist in enumerate(initial_distributions):
            relaxation_time = calculate_relaxation_time(P, initial_dist, pi, epsilon)
            print(f"  начальное распределение {idx+1}: n* = {relaxation_time}")
    
    # анализ собственных значений для теоретической оценки
    eigenvalues, eigenvectors = eig(P.T)
    eigenvalues = np.real(eigenvalues)
    eigenvalues_sorted = np.sort(eigenvalues)[::-1]  # по убыванию
    
    print(f"\nсобственные значения матрицы P^T: {eigenvalues_sorted}")
    second_largest = eigenvalues_sorted[1]
    theoretical_relaxation = -1 / np.log(abs(second_largest))
    print(f"теоретическое время релаксации: {theoretical_relaxation:.2f}")
    
    # дополнительный анализ: проверка эргодичности
    print("\n4. проверка эргодичности")
    
    # вычисляем P^n для больших n
    Pn = P.copy()
    for n in [5, 10, 20, 50]:
        Pn = Pn @ P
        print(f"\nP^{n+1}:")
        print(Pn)
        print(f"расхождение строк: {np.std(Pn, axis=0)}")
    
    print("\nанализ завершен!")

if __name__ == "__main__":
    main()