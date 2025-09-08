import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns

# вариант 41
n = 41

# показательное распределение
def exponential_distribution():
    # параметр lambda = n + 1 = 42
    lam = n + 1
    
    # генерация 10000 случайных чисел
    data_10000 = np.random.exponential(1/lam, 10000)
    data_1000 = data_10000[:1000]
    data_100 = data_10000[:100]
    
    # теоретическая плотность
    x = np.linspace(0, 0.5, 1000)
    theoretical_pdf = lam * np.exp(-lam * x)
    
    # построение графиков
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.hist(data_10000, bins=50, density=True, alpha=0.7, label='эмпирическая (10000)')
    plt.plot(x, theoretical_pdf, 'r-', label='теоретическая')
    plt.title('показательное распределение (10000 чисел)')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.hist(data_1000, bins=30, density=True, alpha=0.7, label='эмпирическая (1000)')
    plt.plot(x, theoretical_pdf, 'r-', label='теоретическая')
    plt.title('показательное распределение (1000 чисел)')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.hist(data_100, bins=20, density=True, alpha=0.7, label='эмпирическая (100)')
    plt.plot(x, theoretical_pdf, 'r-', label='теоретическая')
    plt.title('показательное распределение (100 чисел)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('lab1/exponential_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

# нормальное распределение
def normal_distribution():
    # параметр mu = n + 2 = 43
    mu = n + 2
    sigma = 5.0  # произвольная дисперсия
    
    # генерация 10000 случайных чисел
    data_10000 = np.random.normal(mu, sigma, 10000)
    data_1000 = data_10000[:1000]
    data_100 = data_10000[:100]
    
    # теоретическая плотность
    x = np.linspace(mu - 4*sigma, mu + 4*sigma, 1000)
    theoretical_pdf = stats.norm.pdf(x, mu, sigma)
    
    # построение графиков
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.hist(data_10000, bins=50, density=True, alpha=0.7, label='эмпирическая (10000)')
    plt.plot(x, theoretical_pdf, 'r-', label='теоретическая')
    plt.title('нормальное распределение (10000 чисел)')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.hist(data_1000, bins=30, density=True, alpha=0.7, label='эмпирическая (1000)')
    plt.plot(x, theoretical_pdf, 'r-', label='теоретическая')
    plt.title('нормальное распределение (1000 чисел)')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.hist(data_100, bins=20, density=True, alpha=0.7, label='эмпирическая (100)')
    plt.plot(x, theoretical_pdf, 'r-', label='теоретическая')
    plt.title('нормальное распределение (100 чисел)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('lab1/normal_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

# закон больших чисел для нормального распределения
def law_of_large_numbers():
    mu = n
    sigma_values = [1, 3, 5]  # три различные дисперсии
    
    plt.figure(figsize=(15, 5))
    
    for i, sigma in enumerate(sigma_values):
        sample_sizes = np.arange(10, 10001, 10)
        sample_means = []
        
        data = np.random.normal(mu, sigma, 10000)
        
        for size in sample_sizes:
            sample_mean = np.mean(data[:size])
            sample_means.append(sample_mean)
        
        plt.subplot(1, 3, i+1)
        plt.plot(sample_sizes, sample_means, label=f'выборочное среднее (σ={sigma})')
        plt.axhline(y=mu, color='r', linestyle='--', label=f'теоретическое среднее = {mu}')
        plt.title(f'закон больших чисел (σ={sigma})')
        plt.xlabel('размер выборки')
        plt.ylabel('среднее значение')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('lab1/law_of_large_numbers.png', dpi=300, bbox_inches='tight')
    plt.show()

# центральная предельная теорема
def central_limit_theorem():
    # генерация 10000 случайных чисел через цпт
    # берем сумму 30 равномерно распределенных случайных величин
    n_samples = 10000
    n_sum = 30
    
    # равномерное распределение на [0,1]
    uniform_sums = []
    for _ in range(n_samples):
        uniform_sample = np.random.uniform(0, 1, n_sum)
        uniform_sums.append(np.sum(uniform_sample))
    
    uniform_sums = np.array(uniform_sums)
    
    # нормализация к стандартному нормальному распределению
    normalized_sums = (uniform_sums - n_sum/2) / np.sqrt(n_sum/12)
    
    # построение гистограммы
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.hist(uniform_sums, bins=50, density=True, alpha=0.7, color='blue')
    plt.title('гистограмма суммы 30 равномерных сл.в.')
    plt.xlabel('значение')
    plt.ylabel('плотность')
    
    plt.subplot(2, 2, 2)
    plt.hist(normalized_sums, bins=50, density=True, alpha=0.7, color='green', label='нормализованные суммы')
    x = np.linspace(-4, 4, 1000)
    plt.plot(x, stats.norm.pdf(x, 0, 1), 'r-', label='стандартное нормальное')
    plt.title('цпт: нормализованные суммы')
    plt.xlabel('значение')
    plt.ylabel('плотность')
    plt.legend()
    
    # тест колмогорова-смирнова
    ks_statistic, p_value = stats.kstest(normalized_sums, 'norm')
    
    plt.subplot(2, 1, 2)
    plt.text(0.1, 0.8, f'тест колмогорова-смирнова:', fontsize=14, transform=plt.gca().transAxes)
    plt.text(0.1, 0.7, f'статистика: {ks_statistic:.4f}', fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.6, f'p-value: {p_value:.4f}', fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.5, f'гипотеза о нормальности: {"принимается" if p_value > 0.05 else "отклоняется"}', 
             fontsize=12, transform=plt.gca().transAxes)
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('lab1/central_limit_theorem.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return ks_statistic, p_value

# распределение парето
def pareto_distribution():
    # параметры: x0 = 2, alpha = n + 5 = 46
    x0 = 2
    alpha = n + 5
    
    # генерация методом обратной функции
    # F(x) = 1 - (x0/x)^alpha
    # F^(-1)(u) = x0 / (1-u)^(1/alpha)
    u = np.random.uniform(0, 1, 10000)
    pareto_data = x0 / ((1 - u) ** (1/alpha))
    
    # теоретическая плотность
    x = np.linspace(x0, 10, 1000)
    theoretical_pdf = (alpha * (x0 ** alpha)) / (x ** (alpha + 1))
    
    # построение графиков
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.hist(pareto_data[pareto_data <= 10], bins=50, density=True, alpha=0.7, label='эмпирическая')
    plt.plot(x, theoretical_pdf, 'r-', label='теоретическая')
    plt.title('распределение парето')
    plt.xlabel('значение')
    plt.ylabel('плотность')
    plt.legend()
    plt.xlim(2, 10)
    
    plt.subplot(2, 2, 2)
    plt.hist(pareto_data[pareto_data <= 10], bins=50, density=True, alpha=0.7, label='эмпирическая')
    plt.plot(x, theoretical_pdf, 'r-', label='теоретическая')
    plt.title('распределение парето (логарифмический масштаб)')
    plt.xlabel('значение')
    plt.ylabel('плотность')
    plt.yscale('log')
    plt.legend()
    plt.xlim(2, 10)
    
    # статистики
    plt.subplot(2, 1, 2)
    mean_theoretical = (alpha * x0) / (alpha - 1) if alpha > 1 else float('inf')
    mean_empirical = np.mean(pareto_data[pareto_data <= 100])  # ограничиваем выбросы
    
    plt.text(0.1, 0.8, f'параметры распределения парето:', fontsize=14, transform=plt.gca().transAxes)
    plt.text(0.1, 0.7, f'x0 = {x0}, α = {alpha}', fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.6, f'теоретическое среднее: {mean_theoretical:.4f}', fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.5, f'эмпирическое среднее: {mean_empirical:.4f}', fontsize=12, transform=plt.gca().transAxes)
    plt.text(0.1, 0.4, f'количество сгенерированных чисел: {len(pareto_data)}', fontsize=12, transform=plt.gca().transAxes)
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('lab1/pareto_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return pareto_data

if __name__ == "__main__":
    
    
    print("1. показательное распределение")
    exponential_distribution()
    
    print("2. нормальное распределение")
    normal_distribution()
    
    print("3. закон больших чисел")
    law_of_large_numbers()
    
    print("4. центральная предельная теорема и тест колмогорова-смирнова")
    ks_stat, p_val = central_limit_theorem()
    
    print("5. распределение парето")
    pareto_data = pareto_distribution()
    
    print("работа завершена!")