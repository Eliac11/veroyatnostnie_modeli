import numpy as np
import matplotlib.pyplot as plt
import heapq
from dataclasses import dataclass
from typing import List, Tuple
from enum import Enum

class EventType(Enum):
    ARRIVAL = "arrival"
    DEPARTURE_1 = "departure_1"
    DEPARTURE_2 = "departure_2"
    END_ARRIVALS = "end_arrivals"

@dataclass
class Event:
    time: float
    event_type: EventType
    customer_id: int = -1

class TandemQueue:
    def __init__(self, arrival_rate: float, service_rate_1: float, service_rate_2: float):
        self.lam = arrival_rate      # интенсивность прибытия λ
        self.mu1 = service_rate_1    # интенсивность обслуживания на сервере 1
        self.mu2 = service_rate_2    # интенсивность обслуживания на сервере 2
        
        # состояние системы
        self.current_time = 0.0
        self.n1 = 0  # количество клиентов в сисптеме 1 (в очереди + на обслуживании)
        self.n2 = 0  # количество клиентов в системе 2 (в очереди + на обслуживании)
        
        # счетчики
        self.arrival_count = 0
        self.departure_count = 0
        self.next_customer_id = 1
        
        # список событий (min-heap)
        self.event_list = []
        
        # время обслуживания клиентов на серверах
        self.server_1_busy_until = 0.0
        self.server_2_busy_until = 0.0
        
        # выходные данные
        self.arrival_times = {}      # A1(n) - время прибытия клиента n
        self.server2_times = {}      # A2(n) - время обращения к серверу 2
        self.departure_times = {}    # D(n) - время завершения обслуживания
        
        # для сбора статистики
        self.n1_history = []         # история изменения n1
        self.n2_history = []         # история изменения n2
        self.time_history = []       # временные метки
        
        # интегралы для расчета средних значений
        self.area_n1 = 0.0
        self.area_n2 = 0.0
        self.last_change_time = 0.0
        
    def schedule_event(self, event: Event):
        heapq.heappush(self.event_list, (event.time, event))
    
    def generate_interarrival_time(self):
        return np.random.exponential(1.0 / self.lam)
    
    def generate_service_time_1(self):
        return np.random.exponential(1.0 / self.mu1)
    
    def generate_service_time_2(self):
        return np.random.exponential(1.0 / self.mu2)
    
    def update_areas(self, new_time):
        # обновляем интегралы для расчета средних
        dt = new_time - self.last_change_time
        self.area_n1 += self.n1 * dt
        self.area_n2 += self.n2 * dt
        self.last_change_time = new_time
    
    def record_state(self):
        # записываем текущее состояние для построения графиков
        self.n1_history.append(self.n1)
        self.n2_history.append(self.n2)
        self.time_history.append(self.current_time)
    
    def process_arrival(self, customer_id):
        # обновляем область под кривой
        self.update_areas(self.current_time)
        
        # записываем время прибытия
        self.arrival_times[customer_id] = self.current_time
        self.arrival_count += 1
        
        # клиент поступает в систему 1
        self.n1 += 1
        
        # если сервер 1 свободен, начинаем обслуживание
        if self.current_time >= self.server_1_busy_until:
            service_time = self.generate_service_time_1()
            departure_time = self.current_time + service_time
            self.server_1_busy_until = departure_time
            
            # планируем завершение обслуживания на сервере 1
            departure_event = Event(departure_time, EventType.DEPARTURE_1, customer_id)
            self.schedule_event(departure_event)
        
        self.record_state()
    
    def process_departure_1(self, customer_id):
        # обновляем область под кривой
        self.update_areas(self.current_time)
        
        # клиент покидает систему 1
        self.n1 -= 1
        
        # записываем время обращения к серверу 2
        self.server2_times[customer_id] = self.current_time
        
        # клиент поступает в систему 2
        self.n2 += 1
        
        # если сервер 2 свободен, начинаем обслуживание
        if self.current_time >= self.server_2_busy_until:
            service_time = self.generate_service_time_2()
            departure_time = self.current_time + service_time
            self.server_2_busy_until = departure_time
            
            # планируем завершение обслуживания на сервере 2
            departure_event = Event(departure_time, EventType.DEPARTURE_2, customer_id)
            self.schedule_event(departure_event)
        
        # если в системе 1 есть клиенты в очереди, начинаем обслуживание следующего
        if self.n1 > 0:
            # находим следующего клиента в очереди
            # это упрощение - в реальности нужна более сложная логика
            next_customer = self.next_customer_id
            for cid, arrival_time in self.arrival_times.items():
                if cid not in self.server2_times and cid != customer_id:
                    next_customer = cid
                    break
            
            service_time = self.generate_service_time_1()
            departure_time = self.current_time + service_time
            self.server_1_busy_until = departure_time
            
            departure_event = Event(departure_time, EventType.DEPARTURE_1, next_customer)
            self.schedule_event(departure_event)
        
        self.record_state()
    
    def process_departure_2(self, customer_id):
        # обновляем область под кривой
        self.update_areas(self.current_time)
        
        # клиент покидает систему 2 и всю систему
        self.n2 -= 1
        self.departure_count += 1
        
        # записываем время завершения обслуживания
        self.departure_times[customer_id] = self.current_time
        
        # если в системе 2 есть клиенты в очереди, начинаем обслуживание следующего
        if self.n2 > 0:
            # находим следующего клиента в очереди системы 2
            next_customer = self.next_customer_id
            for cid, server2_time in self.server2_times.items():
                if cid not in self.departure_times and cid != customer_id:
                    next_customer = cid
                    break
            
            service_time = self.generate_service_time_2()
            departure_time = self.current_time + service_time
            self.server_2_busy_until = departure_time
            
            departure_event = Event(departure_time, EventType.DEPARTURE_2, next_customer)
            self.schedule_event(departure_event)
        
        self.record_state()
    
    def simulate(self, time_limit: float):
        # планируем первое прибытие
        first_arrival_time = self.generate_interarrival_time()
        first_arrival = Event(first_arrival_time, EventType.ARRIVAL, self.next_customer_id)
        self.schedule_event(first_arrival)
        self.next_customer_id += 1
        
        # планируем окончание прибытий
        end_arrivals = Event(time_limit, EventType.END_ARRIVALS)
        self.schedule_event(end_arrivals)
        
        arrivals_ended = False
        
        # основной цикл событий
        while self.event_list:
            event_time, event = heapq.heappop(self.event_list)
            self.current_time = event_time
            
            if event.event_type == EventType.ARRIVAL and not arrivals_ended:
                self.process_arrival(event.customer_id)
                
                # планируем следующее прибытие
                next_arrival_time = self.current_time + self.generate_interarrival_time()
                if next_arrival_time <= time_limit:
                    next_arrival = Event(next_arrival_time, EventType.ARRIVAL, self.next_customer_id)
                    self.schedule_event(next_arrival)
                    self.next_customer_id += 1
                    
            elif event.event_type == EventType.DEPARTURE_1:
                self.process_departure_1(event.customer_id)
                
            elif event.event_type == EventType.DEPARTURE_2:
                self.process_departure_2(event.customer_id)
                
            elif event.event_type == EventType.END_ARRIVALS:
                arrivals_ended = True
            
            # если после времени T нет клиентов в системе, заканчиваем
            if arrivals_ended and self.n1 == 0 and self.n2 == 0:
                break
        
        # финализируем статистику
        self.update_areas(self.current_time)
    
    def get_statistics(self):
        if self.current_time == 0:
            return {}
        
        # средние количества клиентов в системах
        mean_n1 = self.area_n1 / self.current_time
        mean_n2 = self.area_n2 / self.current_time
        
        # время завершения последнего обслуживания после T
        completion_time_after_T = 0
        if hasattr(self, 'time_limit'):
            completion_time_after_T = max(0, self.current_time - self.time_limit)
        
        # среднее время пребывания в системе (для завершенных клиентов)
        residence_times = []
        for customer_id in self.departure_times:
            if customer_id in self.arrival_times:
                residence_time = self.departure_times[customer_id] - self.arrival_times[customer_id]
                residence_times.append(residence_time)
        
        mean_residence_time = np.mean(residence_times) if residence_times else 0
        
        return {
            'mean_n1': mean_n1,
            'mean_n2': mean_n2,
            'completion_time_after_T': completion_time_after_T,
            'mean_residence_time': mean_residence_time,
            'total_arrivals': self.arrival_count,
            'total_departures': self.departure_count,
            'simulation_time': self.current_time
        }

def run_multiple_simulations(lam: float, mu1: float, mu2: float, T: float, N: int = 1000):
    """запуск множественных симуляций"""
    results = {
        'mean_n1': [],
        'mean_n2': [],
        'completion_time_after_T': [],
        'mean_residence_time': []
    }
    
    print(f"запуск {N} симуляций...")
    
    for i in range(N):
        if (i + 1) % 100 == 0:
            print(f"  симуляция {i + 1}/{N}")
        
        # создаем новую систему для каждой симуляции
        system = TandemQueue(lam, mu1, mu2)
        system.time_limit = T
        system.simulate(T)
        
        stats = system.get_statistics()
        
        results['mean_n1'].append(stats['mean_n1'])
        results['mean_n2'].append(stats['mean_n2'])
        results['completion_time_after_T'].append(stats['completion_time_after_T'])
        results['mean_residence_time'].append(stats['mean_residence_time'])
    
    return results

def main():
    print("лабораторная работа 4 - дискретно-событийная модель")
    print("=" * 60)
    
    # параметры системы
    lam = 2.0    # интенсивность прибытия
    mu1 = 3.0    # интенсивность обслуживания на сервере 1
    mu2 = 4.0    # интенсивность обслуживания на сервере 2
    T = 100.0    # время моделирования
    N = 1000     # количество прогонов
    
    print(f"параметры системы:")
    print(f"  λ = {lam} (интенсивность прибытия)")
    print(f"  μ1 = {mu1} (интенсивность обслуживания сервера 1)")
    print(f"  μ2 = {mu2} (интенсивность обслуживания сервера 2)")
    print(f"  T = {T} (время моделирования)")
    print(f"  N = {N} (количество прогонов)")
    print()
    
    # теоретические значения для проверки (система M/M/1/∞ в серии)
    rho1 = lam / mu1
    rho2 = lam / mu2
    
    print(f"коэффициенты загрузки:")
    print(f"  ρ1 = λ/μ1 = {rho1:.3f}")
    print(f"  ρ2 = λ/μ2 = {rho2:.3f}")
    
    if rho1 < 1 and rho2 < 1:
        theoretical_n1 = rho1 / (1 - rho1)
        theoretical_n2 = rho2 / (1 - rho2)
        theoretical_w = (1/mu1) / (1 - rho1) + (1/mu2) / (1 - rho2)
        
        print(f"теоретические значения (стационарное состояние):")
        print(f"  E[N1] = {theoretical_n1:.4f}")
        print(f"  E[N2] = {theoretical_n2:.4f}")
        print(f"  E[T] = {theoretical_w:.4f}")
    else:
        print("система нестабильна (ρ ≥ 1)")
    
    print()
    
    # запуск множественных симуляций
    results = run_multiple_simulations(lam, mu1, mu2, T, N)
    
    # анализ результатов
    print("результаты симуляции:")
    print("-" * 40)
    
    mean_n1 = np.mean(results['mean_n1'])
    std_n1 = np.std(results['mean_n1'])
    print(f"среднее число клиентов в сmo 1: {mean_n1:.4f} ± {std_n1:.4f}")
    
    mean_n2 = np.mean(results['mean_n2'])
    std_n2 = np.std(results['mean_n2'])
    print(f"среднее число клиентов в сmo 2: {mean_n2:.4f} ± {std_n2:.4f}")
    
    mean_completion_time = np.mean(results['completion_time_after_T'])
    std_completion_time = np.std(results['completion_time_after_T'])
    print(f"среднее время завершения после T: {mean_completion_time:.4f} ± {std_completion_time:.4f}")
    
    mean_residence = np.mean(results['mean_residence_time'])
    std_residence = np.std(results['mean_residence_time'])
    print(f"среднее время пребывания (первые 10000 клиентов): {mean_residence:.4f} ± {std_residence:.4f}")
    
    print()
    
    # сравнение с теоретическими значениями
    if rho1 < 1 and rho2 < 1:
        print("сравнение с теорией:")
        print("-" * 30)
        error_n1 = abs(mean_n1 - theoretical_n1) / theoretical_n1 * 100
        error_n2 = abs(mean_n2 - theoretical_n2) / theoretical_n2 * 100
        error_t = abs(mean_residence - theoretical_w) / theoretical_w * 100
        
        print(f"ошибка E[N1]: {error_n1:.2f}%")
        print(f"ошибка E[N2]: {error_n2:.2f}%")
        print(f"ошибка E[T]: {error_t:.2f}%")
    
    # построение графиков
    print("\nпостроение графиков...")
    
    # график 1: гистограммы результатов
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].hist(results['mean_n1'], bins=30, alpha=0.7, color='blue')
    axes[0, 0].axvline(mean_n1, color='red', linestyle='--', label=f'среднее = {mean_n1:.3f}')
    if rho1 < 1:
        axes[0, 0].axvline(theoretical_n1, color='green', linestyle='--', label=f'теория = {theoretical_n1:.3f}')
    axes[0, 0].set_title('распределение среднего числа клиентов в сmo 1')
    axes[0, 0].set_xlabel('E[N1]')
    axes[0, 0].set_ylabel('частота')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].hist(results['mean_n2'], bins=30, alpha=0.7, color='orange')
    axes[0, 1].axvline(mean_n2, color='red', linestyle='--', label=f'среднее = {mean_n2:.3f}')
    if rho2 < 1:
        axes[0, 1].axvline(theoretical_n2, color='green', linestyle='--', label=f'теория = {theoretical_n2:.3f}')
    axes[0, 1].set_title('распределение среднего числа клиентов в сmo 2')
    axes[0, 1].set_xlabel('E[N2]')
    axes[0, 1].set_ylabel('частота')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].hist(results['completion_time_after_T'], bins=30, alpha=0.7, color='green')
    axes[1, 0].axvline(mean_completion_time, color='red', linestyle='--', label=f'среднее = {mean_completion_time:.3f}')
    axes[1, 0].set_title('время завершения после T')
    axes[1, 0].set_xlabel('время')
    axes[1, 0].set_ylabel('частота')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].hist(results['mean_residence_time'], bins=30, alpha=0.7, color='purple')
    axes[1, 1].axvline(mean_residence, color='red', linestyle='--', label=f'среднее = {mean_residence:.3f}')
    if rho1 < 1 and rho2 < 1:
        axes[1, 1].axvline(theoretical_w, color='green', linestyle='--', label=f'теория = {theoretical_w:.3f}')
    axes[1, 1].set_title('среднее время пребывания в системе')
    axes[1, 1].set_xlabel('время')
    axes[1, 1].set_ylabel('частота')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('lab4/tandem_queue_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # график 2: пример траектории одной симуляции
    print("построение примера траектории...")
    
    example_system = TandemQueue(lam, mu1, mu2)
    example_system.simulate(20.0)  # короткая симуляция для примера
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.step(example_system.time_history, example_system.n1_history, where='post', label='сmo 1', color='blue')
    plt.step(example_system.time_history, example_system.n2_history, where='post', label='сmo 2', color='orange')
    plt.title('пример траектории системы')
    plt.xlabel('время')
    plt.ylabel('количество клиентов')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 1, 2)
    total_customers = [n1 + n2 for n1, n2 in zip(example_system.n1_history, example_system.n2_history)]
    plt.step(example_system.time_history, total_customers, where='post', color='red', label='всего в системе')
    plt.title('общее количество клиентов в системе')
    plt.xlabel('время')
    plt.ylabel('количество клиентов')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('lab4/tandem_queue_trajectory.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("анализ завершен!")

if __name__ == "__main__":
    main()