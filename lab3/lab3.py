import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import scipy.special

# рекурсия линдли
def lindley_recursion(W0, service_times, interarrival_times):
    W = [W0]
    for i in range(len(service_times)):
        W_next = max(0, W[i] + service_times[i] - interarrival_times[i])
        W.append(W_next)
    return np.array(W)

# генерация времен обслуживания и интервалов прихода
def generate_times(system_type, n_customers, rho):
    """
    system_type: тип системы ('MM1', 'MPareto1', 'ParetoM1', 'ParetoPareto1', 'MNorm1')
    n_customers: количество клиентов
    rho: коэффициент загрузки (rho < 1 для стабильности, rho > 1 для нестабильности)
    """
    
    # параметры для парето и нормального распределения
    pareto_alpha = 2.5  # форма для парето (должна быть > 2 для конечного среднего)
    pareto_scale = 1.0  # масштаб для парето
    norm_std = 0.5      # стандартное отклонение для нормального
    
    # базовые параметры
    lambda_base = 1.0  # базовая интенсивность прибытия
    
    if system_type == 'MM1':
        # M/M/1: экспоненциальные интервалы и времена обслуживания
        mu = lambda_base / rho  # интенсивность обслуживания для заданного rho
        interarrival_times = np.random.exponential(1/lambda_base, n_customers)
        service_times = np.random.exponential(1/mu, n_customers)
        
    elif system_type == 'MPareto1':
        # M/Pareto/1: экспоненциальные интервалы, времена обслуживания по парето
        pareto_mean = pareto_scale * pareto_alpha / (pareto_alpha - 1)
        mu = lambda_base / rho
        pareto_scale_adj = mu / pareto_mean * pareto_scale
        
        interarrival_times = np.random.exponential(1/lambda_base, n_customers)
        service_times = stats.pareto.rvs(pareto_alpha, scale=pareto_scale_adj, size=n_customers)
        
    elif system_type == 'ParetoM1':
        # Pareto/M/1: интервалы по парето, экспоненциальные времена обслуживания
        pareto_mean = pareto_scale * pareto_alpha / (pareto_alpha - 1)
        lambda_adj = 1 / (pareto_mean / lambda_base)
        mu = lambda_base / rho
        
        # генерируем парето интервалы (минимальное значение = pareto_scale)
        interarrival_times = stats.pareto.rvs(pareto_alpha, scale=pareto_scale, size=n_customers)
        service_times = np.random.exponential(1/mu, n_customers)
        
    elif system_type == 'ParetoPareto1':
        # Pareto/Pareto/1: оба распределения парето
        pareto_mean = pareto_scale * pareto_alpha / (pareto_alpha - 1)
        
        interarrival_times = stats.pareto.rvs(pareto_alpha, scale=pareto_scale, size=n_customers)
        service_mean = np.mean(interarrival_times) * rho
        service_scale = service_mean * (pareto_alpha - 1) / pareto_alpha
        service_times = stats.pareto.rvs(pareto_alpha, scale=service_scale, size=n_customers)
        
    elif system_type == 'MNorm1':
        # M/Norm/1: экспоненциальные интервалы, нормальные времена обслуживания
        mu = lambda_base / rho
        
        interarrival_times = np.random.exponential(1/lambda_base, n_customers)
        service_times = np.maximum(0, np.random.normal(mu, norm_std, n_customers))  # обрезаем отрицательные
        
    else:
        raise ValueError(f"неизвестный тип системы: {system_type}")
    
    return interarrival_times, service_times

# формула поллачека-хинчина для M/G/1
def pollaczek_hinchine_formula(lam, service_mean, service_var):
    rho = lam * service_mean
    if rho >= 1:
        return float('inf')
    
    return (lam * (service_mean**2 + service_var)) / (2 * (1 - rho))

# симуляция одного прогона
def simulate_single_run(system_type, n_customers, rho):
    interarrival_times, service_times = generate_times(system_type, n_customers, rho)
    
    # начинаем с пустой системы
    W0 = 0
    waiting_times = lindley_recursion(W0, service_times, interarrival_times)
    
    # возвращаем времена ожидания (без начального W0)
    return waiting_times[:-1], interarrival_times, service_times

# множественные прогоны
def simulate_multiple_runs(system_type, n_customers, rho, n_runs=100):
    all_waiting_times = []
    all_interarrival_times = []
    all_service_times = []
    
    for run in range(n_runs):
        waiting_times, interarrival_times, service_times = simulate_single_run(system_type, n_customers, rho)
        all_waiting_times.append(waiting_times)
        all_interarrival_times.append(interarrival_times)
        all_service_times.append(service_times)
    
    return all_waiting_times, all_interarrival_times, all_service_times

# основной анализ
def main():
    print("лабораторная работа 3 - рекурсия линдли")
    print("=" * 60)
    
    # параметры эксперимента
    n_customers = 10000
    n_runs = 100
    systems = ['MM1', 'MPareto1', 'ParetoM1', 'ParetoPareto1', 'MNorm1']
    rho_values = {'stable': 0.8, 'unstable': 1.2}  # Eτ > ES и Eτ < ES
    
    results = {}
    
    # анализ каждой системы
    for system in systems:
        print(f"\nанализ системы {system}")
        print("-" * 40)
        results[system] = {}
        
        for case_name, rho in rho_values.items():
            print(f"\nслучай {case_name} (ρ = {rho}):")
            
            # множественные прогоны
            waiting_times_runs, interarrival_runs, service_runs = simulate_multiple_runs(
                system, n_customers, rho, n_runs)
            
            # средние времена ожидания по всем прогонам
            mean_waiting_times = []
            for waiting_times in waiting_times_runs:
                mean_waiting_times.append(np.mean(waiting_times))
            
            overall_mean_waiting = np.mean(mean_waiting_times)
            std_waiting = np.std(mean_waiting_times)
            
            print(f"  среднее время ожидания: {overall_mean_waiting:.4f} ± {std_waiting:.4f}")
            
            # для системы M/G/1 сравниваем с формулой поллачека-хинчина
            if system in ['MM1', 'MPareto1', 'MNorm1']:
                # вычисляем параметры для формулы
                service_sample = service_runs[0]  # берем первый прогон для оценки параметров
                interarrival_sample = interarrival_runs[0]
                
                lam = 1 / np.mean(interarrival_sample)
                service_mean = np.mean(service_sample)
                service_var = np.var(service_sample)
                
                theoretical_waiting = pollaczek_hinchine_formula(lam, service_mean, service_var)
                
                print(f"  теоретическое время ожидания (поллачек-хинчин): {theoretical_waiting:.4f}")
                if theoretical_waiting != float('inf'):
                    relative_error = abs(overall_mean_waiting - theoretical_waiting) / theoretical_waiting * 100
                    print(f"  относительная ошибка: {relative_error:.2f}%")
            
            # оценка среднего размера очереди по формуле литтла: L = λW
            interarrival_sample = interarrival_runs[0]
            lam = 1 / np.mean(interarrival_sample)
            queue_length = lam * overall_mean_waiting
            print(f"  средний размер очереди (формула литтла): {queue_length:.4f}")
            
            results[system][case_name] = {
                'mean_waiting': overall_mean_waiting,
                'std_waiting': std_waiting,
                'queue_length': queue_length,
                'waiting_times_runs': waiting_times_runs[:5]  # сохраняем только первые 5 для графиков
            }
    
    # построение графиков
    print("\nпостроение графиков...")
    
    # график 1: сравнение средних времен ожидания
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, system in enumerate(systems):
        ax = axes[idx]
        
        stable_data = results[system]['stable']['waiting_times_runs']
        unstable_data = results[system]['unstable']['waiting_times_runs']
        
        # строим несколько траекторий для каждого случая
        for i, run_data in enumerate(stable_data):
            if i < 3:  # показываем только первые 3 прогона
                ax.plot(run_data[:1000], alpha=0.7, color='blue', linewidth=0.8)
        
        for i, run_data in enumerate(unstable_data):
            if i < 3:
                ax.plot(run_data[:1000], alpha=0.7, color='red', linewidth=0.8)
        
        ax.set_title(f'система {system}')
        ax.set_xlabel('номер клиента')
        ax.set_ylabel('время ожидания')
        ax.legend(['ρ = 0.8 (стабильная)', 'ρ = 1.2 (нестабильная)'])
        ax.grid(True, alpha=0.3)
    
    # удаляем лишний subplot
    axes[-1].remove()
    
    plt.tight_layout()
    plt.savefig('lab3/lindley_recursion_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # график 2: гистограммы времен ожидания
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, system in enumerate(systems):
        ax = axes[idx]
        
        # объединяем все времена ожидания из всех прогонов
        stable_all = np.concatenate(results[system]['stable']['waiting_times_runs'])
        unstable_all = np.concatenate(results[system]['unstable']['waiting_times_runs'])
        
        # ограничиваем для лучшей визуализации
        stable_filtered = stable_all[stable_all < np.percentile(stable_all, 95)]
        unstable_filtered = unstable_all[unstable_all < np.percentile(unstable_all, 95)]
        
        ax.hist(stable_filtered, bins=50, alpha=0.7, color='blue', density=True, label='ρ = 0.8')
        ax.hist(unstable_filtered, bins=50, alpha=0.7, color='red', density=True, label='ρ = 1.2')
        
        ax.set_title(f'распределение времен ожидания ({system})')
        ax.set_xlabel('время ожидания')
        ax.set_ylabel('плотность')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    axes[-1].remove()
    
    plt.tight_layout()
    plt.savefig('lab3/waiting_time_distributions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # сводная таблица результатов
    print("\nсводная таблица результатов:")
    print("=" * 80)
    print(f"{'система':<15} {'случай':<10} {'E[W]':<10} {'std[W]':<10} {'E[L]':<10}")
    print("-" * 80)
    
    for system in systems:
        for case_name in ['stable', 'unstable']:
            data = results[system][case_name]
            print(f"{system:<15} {case_name:<10} {data['mean_waiting']:<10.4f} {data['std_waiting']:<10.4f} {data['queue_length']:<10.4f}")
    
    print("\nанализ завершен!")

if __name__ == "__main__":
    main()