import React from 'react';

interface MetricCardProps {
    label: string;
    value: string | number;
    unit?: string;
}

export const MetricCard: React.FC<MetricCardProps> = ({ label, value, unit }) => {
    return (
        <div style={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            background: '#222',
            padding: '1rem',
            borderRadius: '8px',
            width: '120px',
            color: '#fff'
        }}>
            <span style={{ fontSize: '0.8rem', color: '#888', marginBottom: '0.5rem' }}>{label}</span>
            <span style={{ color: '#4CAF50', fontWeight: 'bold', fontSize: '1.2rem' }}>
                {value}
                {unit && <span style={{ fontSize: '0.8rem', marginLeft: '2px' }}>{unit}</span>}
            </span>
        </div>
    );
};
