import { Link, useLocation } from 'react-router-dom';
import { motion } from 'framer-motion';
import { FaBrain,FaLayerGroup, FaFlask, FaCode, FaSun, FaMoon } from 'react-icons/fa';
import DeepLearningLogo from '../assets/deep-learning.png';

const Header = ({ theme, toggleTheme }) => {
  const location = useLocation();
  const navItems = [
    { path: '/', label: 'Model Açıklaması', icon: <FaLayerGroup /> },
    { path: '/test', label: 'Model Testi', icon: <FaFlask /> },
  ];

  return (
    <header className="app-header">
      <div className="container">
        <div className="header-content">
          <motion.div
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.5 }}
          >
            <Link to="/" className="logo">
              <div className="logo-icon">
                <img src={DeepLearningLogo} alt="Deep Learning Logo" width={32} height={32} />
              </div>
              <div className="logo-text">
                Salary<span>AI</span>
              </div>
            </Link>
          </motion.div>

          <nav className="nav-links">
            {navItems.map((item, index) => {
              const isActive = location.pathname === item.path;
              return (
                <motion.div
                  key={item.path}
                  initial={{ opacity: 0, y: -20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.5, delay: index * 0.1 }}
                >
                  <Link
                    to={item.path}
                    className={`nav-link ${isActive ? 'active' : ''}`}
                  >
                    {item.icon}
                    <span>{item.label}</span>
                  </Link>
                </motion.div>
              );
            })}
            {/* Tema geçiş butonu */}
            <button
              className="theme-toggle-btn"
              onClick={toggleTheme}
              aria-label="Tema Değiştir"
              style={{ marginLeft: 16, background: 'none', border: 'none', cursor: 'pointer', color: 'inherit', fontSize: 22 }}
            >
              {theme === 'light' ? <FaMoon /> : <FaSun />}
            </button>
          </nav>
        </div>
      </div>
    </header>
  );
};

export default Header;