import React from 'react';

interface ProbabilityMeterProps {
    probability: number; // 0.0 to 1.0
}

export const ProbabilityMeter: React.FC<ProbabilityMeterProps> = ({ probability }) => {
    const percent = Math.round(probability * 100);

    return (
        <div style={{ width: '100%', maxWidth: '600px', margin: '2rem auto' }}>
            <div style={{
                height: '24px',
                background: '#333',
                borderRadius: '12px',
                overflow: 'hidden',
                position: 'relative'
            }}>
                <div style={{
                    height: '100%',
                    width: `${percent}%`,
                    background: 'linear-gradient(90deg, #4CAF50, #ff9800, #F44336)',
                    transition: 'width 0.2s ease-out'
                }} />
            </div>
            <div style={{
                marginTop: '0.5rem',
                textAlign: 'center',
                color: '#aaa',
                fontSize: '0.9rem'
            }}>
                Pathology Probability: <span style={{ color: '#fff', fontWeight: 'bold' }}>{percent}%</span>
            </div>
        </div>
    );
};
