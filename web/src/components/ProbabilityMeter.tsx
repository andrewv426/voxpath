import React from 'react';

interface ProbabilityMeterProps {
    probability: number | null; // 0.0 to 1.0, null until a valid 2 s window is analysed
}

export const ProbabilityMeter: React.FC<ProbabilityMeterProps> = ({ probability }) => {
    const percent = probability === null ? 0 : Math.round(probability * 100);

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
                {probability === null ? (
                    <>Hold a steady &ldquo;ahh&rdquo; for about 2 seconds to get a score</>
                ) : (
                    <>Parkinson&rsquo;s-like voice score: <span style={{ color: '#fff', fontWeight: 'bold' }}>{percent}%</span></>
                )}
            </div>
            <div style={{ marginTop: '0.4rem', textAlign: 'center', color: '#666', fontSize: '0.75rem' }}>
                Model output P(Parkinson&rsquo;s) from a classifier trained on 32 people (UCI Parkinsons dataset).
                Research demo, not a diagnosis.
            </div>
        </div>
    );
};
