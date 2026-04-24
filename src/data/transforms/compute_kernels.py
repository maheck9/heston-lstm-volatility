import numpy as np
import pandas as pd

def generate_event_kernel(df: pd.DataFrame, event_dates: list, tau: int = 5, name: str = 'event') -> pd.DataFrame:
    """
    Generates an exponential decay kernel around specific event dates.
    tau: Decay constant (days).
    """
    df = df.copy()
    event_dates = pd.to_datetime(event_dates)
    dates = pd.to_datetime(df['Date'])
    
    # Calculate days to nearest event (unsigned)
    # We use a matrix approach for speed
    dist_matrix = np.abs((dates.values[:, None] - event_dates.values[None, :]) / np.timedelta64(1, 'D'))
    min_dist = np.min(dist_matrix, axis=1)
    
    df[f'{name}_kernel'] = np.exp(-min_dist / tau)
    # Binary window for immediate impact
    df[f'{name}_window'] = (min_dist <= 2).astype(int)
    
    return df

# Historical/Scheduled Major RBI MPC Dates (Sample - to be extended)
RBI_MPC_DATES = [
    '2024-02-08', '2024-04-05', '2024-06-07', '2024-08-08', '2024-10-09', '2024-12-06',
    '2023-02-08', '2023-04-06', '2023-06-08', '2023-08-10', '2023-10-06', '2023-12-08',
    '2022-02-10', '2022-04-08', '2022-06-08', '2022-08-05', '2022-09-30', '2022-12-07'
]

# Major US Fed Meeting Dates (Sample)
FED_MEET_DATES = [
    '2024-01-31', '2024-03-20', '2024-05-01', '2024-06-12', '2024-07-31', '2024-09-18', '2024-11-07', '2024-12-18',
    '2023-02-01', '2023-03-22', '2023-05-03', '2023-06-14', '2023-07-26', '2023-09-20', '2023-11-01', '2023-12-13'
]

# US CPI Release Dates (Sample)
US_CPI_DATES = [
    '2024-01-11', '2024-02-13', '2024-03-12', '2024-04-10', '2024-05-15', '2024-06-12',
    '2023-01-12', '2023-02-14', '2023-03-14', '2023-04-12', '2023-05-10', '2023-06-13'
]
