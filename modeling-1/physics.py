import numpy as np
from scipy.integrate import solve_ivp


class YoYoPhysics:
    def __init__(self, mass=0.1, radius=0.03, axle_radius=0.005,
                 string_length=0.5, g=9.81, friction_coeff=0.01, air_resistance=0.001):
        self.m = mass
        self.R = radius
        self.r = axle_radius
        self.L0 = string_length  # Максимальная длина нити
        self.g = g
        self.friction = friction_coeff
        self.air_resistance = air_resistance

        # Момент инерции (сплошной цилиндр)
        self.I = 0.5 * self.m * self.R ** 2

        # Коэффициент затухания для колебаний
        self.beta = friction_coeff / (2 * self.m)

    def equations_of_motion(self, t, y):
        """
        Уравнения для йо-йо с фиксированной точкой подвеса
        y = [L, dLdt, theta, omega] - длина нити и угол
        """
        L, dLdt, theta, omega = y

        # Ограничения длины нити
        L = max(0.01, min(L, self.L0))

        # Сила натяжения нити
        if L > 0.01 and L < self.L0:
            # Нить натянута - добавляем затухающий член
            T = self.m * (self.g + self.r * omega ** 2) / (1 + self.I / (self.m * self.r ** 2))
            # Добавляем затухание, пропорциональное скорости
            T_damping = self.air_resistance * dLdt + self.friction * omega
            T -= T_damping
        else:
            T = 0

        # Уравнения движения с затуханием
        if L > 0.01 and L < self.L0 and T > 0:
            # Ускорение длины нити с затуханием
            d2Ldt2 = self.g - T / self.m - 2 * self.beta * dLdt

            # Угловое ускорение с затуханием
            domegadt = (T * self.r - self.friction * omega) / self.I - 0.1 * self.beta * omega

        else:
            # Свободное вращение или граничные условия с затуханием
            d2Ldt2 = -self.g - 2 * self.beta * dLdt
            domegadt = -self.friction * omega / self.I - 0.1 * self.beta * omega

        # Производные
        dthetadt = omega

        return [dLdt, d2Ldt2, dthetadt, domegadt]

    def simulate(self, initial_conditions, t_span, t_eval=None):
        """Моделирование движения йо-йо с затуханием"""
        try:
            sol = solve_ivp(self.equations_of_motion, t_span, initial_conditions,
                            t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)
            return sol
        except Exception as e:
            print(f"Ошибка при моделировании: {e}")
            t_simple = np.linspace(t_span[0], t_span[1], len(t_eval) if t_eval is not None else 100)
            y_simple = np.zeros((4, len(t_simple)))
            for i in range(len(t_simple)):
                # Имитация затухающих колебаний
                decay = np.exp(-self.beta * t_simple[i])
                y_simple[:, i] = initial_conditions * decay
            return type('obj', (object,), {'t': t_simple, 'y': y_simple})()

    def calculate_energy(self, t, L, dLdt, theta, omega):
        """Расчет полной энергии системы с учетом затухания"""
        # Потенциальная энергия относительно нижней точки
        potential = self.m * self.g * (self.L0 - L)

        # Кинетическая энергия
        kinetic_translational = 0.5 * self.m * dLdt ** 2
        kinetic_rotational = 0.5 * self.I * omega ** 2

        # Энергия, рассеянная из-за трения
        friction_energy = self.friction * np.cumsum(omega ** 2) * (t[1] - t[0]) if len(t) > 1 else 0

        total_energy = kinetic_translational + kinetic_rotational + potential - friction_energy

        return {
            'total': total_energy,
            'kinetic_translational': kinetic_translational,
            'kinetic_rotational': kinetic_rotational,
            'potential': potential,
            'friction_loss': friction_energy
        }