// 用户名历史管理类
class UsernameHistoryManager {
    /**
     * 初始化用户名历史管理器
     * @param {Object} options - 配置选项
     * @param {string} options.storageKey - 存储键名
     * @param {number} options.maxLength - 最大存储条数
     */
    constructor(options = {}) {
        this.storageKey = options.storageKey || 'usernameHistory';
        this.maxLength = options.maxLength || 10;
        this.history = this.loadFromStorage();
    }
    
    /**
     * 从localStorage加载历史记录
     * @returns {Array} 历史记录数组
     */
    loadFromStorage() {
        try {
            const stored = localStorage.getItem(this.storageKey);
            return stored ? JSON.parse(stored) : [];
        } catch (error) {
            console.error('加载用户名历史记录失败:', error);
            return [];
        }
    }
    
    /**
     * 保存历史记录到localStorage
     */
    saveToStorage() {
        try {
            localStorage.setItem(this.storageKey, JSON.stringify(this.history));
        } catch (error) {
            console.error('保存用户名历史记录失败:', error);
            // 如果超出存储容量，删除最早的记录
            if (error.name === 'QuotaExceededError' && this.history.length > 0) {
                this.history.pop();
                this.saveToStorage();
            }
        }
    }
    
    /**
     * 添加用户名到历史记录
     * @param {string} username - 用户名
     */
    add(username) {
        if (!username || typeof username !== 'string') return;
        
        // 移除重复项
        const existingIndex = this.history.findIndex(item => item.username === username);
        if (existingIndex > -1) {
            this.history.splice(existingIndex, 1);
        }
        
        // 添加到开头
        this.history.unshift({
            username,
            timestamp: Date.now()
        });
        
        // 限制数量
        if (this.history.length > this.maxLength) {
            this.history = this.history.slice(0, this.maxLength);
        }
        
        this.saveToStorage();
    }
    
    /**
     * 从历史记录中删除指定用户名
     * @param {string} username - 用户名
     */
    remove(username) {
        const existingIndex = this.history.findIndex(item => item.username === username);
        if (existingIndex > -1) {
            this.history.splice(existingIndex, 1);
            this.saveToStorage();
        }
    }
    
    /**
     * 清空所有历史记录
     */
    clear() {
        this.history = [];
        this.saveToStorage();
    }
    
    /**
     * 获取所有历史记录
     * @returns {Array} 历史记录数组
     */
    getAll() {
        return [...this.history];
    }
    
    /**
     * 检查用户名是否存在于历史记录中
     * @param {string} username - 用户名
     * @returns {boolean} 是否存在
     */
    contains(username) {
        return this.history.some(item => item.username === username);
    }
}

// 创建用户名历史管理器实例
const usernameHistoryManager = new UsernameHistoryManager();

document.addEventListener('DOMContentLoaded', function() {
    // 选项卡元素
    const tabButtons = document.querySelectorAll('.tab-button');
    const formTabs = document.querySelectorAll('.form-tab');
    const submitButtons = document.querySelectorAll('.submit-button');
    
    // 登录表单元素
    const loginUsernameInput = document.getElementById('login-username');
    const loginPasswordInput = document.getElementById('login-password');
    const loginUsernameValidation = document.getElementById('login-username-validation');
    const loginForm = document.getElementById('login-form');
    
    // 注册表单元素
    const registerUsernameInput = document.getElementById('register-username');
    const registerPasswordInput = document.getElementById('register-password');
    const registerConfirmPasswordInput = document.getElementById('register-confirm-password');
    const registerUsernameValidation = document.getElementById('register-username-validation');
    const registerPasswordValidation = document.getElementById('register-password-validation');
    const registerForm = document.getElementById('register-form');
    
    // 用户名历史下拉列表相关元素
    let usernameHistoryDropdown = null;
    let selectedIndex = -1;
    let isDropdownVisible = false;
    
    // 创建下拉列表元素
    const createDropdownList = () => {
        if (usernameHistoryDropdown) {
            usernameHistoryDropdown.remove();
        }
        
        usernameHistoryDropdown = document.createElement('div');
        usernameHistoryDropdown.className = 'username-history-dropdown';
        usernameHistoryDropdown.style.position = 'absolute';
        usernameHistoryDropdown.style.backgroundColor = '#fff';
        usernameHistoryDropdown.style.border = '1px solid #ddd';
        usernameHistoryDropdown.style.borderRadius = '4px';
        usernameHistoryDropdown.style.boxShadow = '0 2px 10px rgba(0,0,0,0.1)';
        usernameHistoryDropdown.style.maxHeight = '200px';
        usernameHistoryDropdown.style.overflowY = 'auto';
        usernameHistoryDropdown.style.zIndex = '1000';
        usernameHistoryDropdown.style.width = `${loginUsernameInput.offsetWidth}px`;
        
        const rect = loginUsernameInput.getBoundingClientRect();
        const offsetTop = rect.top + window.scrollY + rect.height;
        const offsetLeft = rect.left + window.scrollX;
        
        usernameHistoryDropdown.style.top = `${offsetTop}px`;
        usernameHistoryDropdown.style.left = `${offsetLeft}px`;
        
        document.body.appendChild(usernameHistoryDropdown);
    };
    
    // 渲染下拉列表
    const renderDropdownList = () => {
        if (!usernameHistoryDropdown) {
            createDropdownList();
        }
        
        const history = usernameHistoryManager.getAll();
        usernameHistoryDropdown.innerHTML = '';
        
        if (history.length === 0) {
            const emptyItem = document.createElement('div');
            emptyItem.className = 'username-history-item empty';
            emptyItem.textContent = '暂无历史记录';
            emptyItem.style.padding = '10px';
            emptyItem.style.color = '#999';
            emptyItem.style.textAlign = 'center';
            usernameHistoryDropdown.appendChild(emptyItem);
            return;
        }
        
        history.forEach((item, index) => {
            const listItem = document.createElement('div');
            listItem.className = 'username-history-item';
            listItem.dataset.username = item.username;
            listItem.dataset.index = index;
            
            // 设置基本样式
            listItem.style.padding = '10px 12px';
            listItem.style.cursor = 'pointer';
            listItem.style.display = 'flex';
            listItem.style.justifyContent = 'space-between';
            listItem.style.alignItems = 'center';
            listItem.style.transition = 'background-color 0.2s';
            
            // 用户名显示
            const usernameSpan = document.createElement('span');
            usernameSpan.textContent = item.username;
            usernameSpan.style.flex = '1';
            
            // 删除按钮
            const deleteButton = document.createElement('button');
            deleteButton.className = 'username-history-delete';
            deleteButton.innerHTML = '&times;';
            deleteButton.style.background = 'none';
            deleteButton.style.border = 'none';
            deleteButton.style.color = '#999';
            deleteButton.style.cursor = 'pointer';
            deleteButton.style.fontSize = '16px';
            deleteButton.style.padding = '2px 6px';
            deleteButton.style.borderRadius = '3px';
            deleteButton.style.transition = 'color 0.2s, background-color 0.2s';
            
            // 删除按钮点击事件
            deleteButton.addEventListener('click', (e) => {
                e.stopPropagation(); // 阻止冒泡
                const username = listItem.dataset.username;
                usernameHistoryManager.remove(username);
                renderDropdownList();
                // 如果删除后列表为空，隐藏下拉框
                if (usernameHistoryManager.getAll().length === 0) {
                    hideDropdownList();
                }
            });
            
            // 悬停效果
            listItem.addEventListener('mouseenter', () => {
                listItem.style.backgroundColor = '#f5f5f5';
            });
            
            listItem.addEventListener('mouseleave', () => {
                listItem.style.backgroundColor = '';
            });
            
            // 点击选择事件
            listItem.addEventListener('click', () => {
                selectHistoryItem(item.username);
            });
            
            listItem.appendChild(usernameSpan);
            listItem.appendChild(deleteButton);
            usernameHistoryDropdown.appendChild(listItem);
        });
    };
    
    // 显示下拉列表
    const showDropdownList = () => {
        if (!usernameHistoryDropdown) {
            createDropdownList();
        }
        renderDropdownList();
        usernameHistoryDropdown.style.display = 'block';
        isDropdownVisible = true;
        selectedIndex = -1;
        updateSelection();
    };
    
    // 隐藏下拉列表
    const hideDropdownList = () => {
        if (usernameHistoryDropdown) {
            usernameHistoryDropdown.style.display = 'none';
            isDropdownVisible = false;
            selectedIndex = -1;
        }
    };
    
    // 选择历史记录项
    const selectHistoryItem = (username) => {
        loginUsernameInput.value = username;
        loginUsernameInput.dispatchEvent(new Event('change'));
        hideDropdownList();
        loginPasswordInput.focus();
    };
    
    // 更新选择状态
    const updateSelection = () => {
        if (!usernameHistoryDropdown) return;
        
        const items = usernameHistoryDropdown.querySelectorAll('.username-history-item:not(.empty)');
        items.forEach((item, index) => {
            if (index === selectedIndex) {
                item.style.backgroundColor = '#e3f2fd';
                item.style.color = '#1976d2';
                // 滚动到可见区域
                item.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            } else {
                item.style.backgroundColor = '';
                item.style.color = '';
            }
        });
    };
    
    // 处理键盘事件
    const handleKeyboardNavigation = (e) => {
        if (!isDropdownVisible) return;
        
        const items = usernameHistoryDropdown.querySelectorAll('.username-history-item:not(.empty)');
        if (items.length === 0) return;
        
        switch (e.key) {
            case 'ArrowDown':
                e.preventDefault();
                selectedIndex = (selectedIndex + 1) % items.length;
                updateSelection();
                break;
            case 'ArrowUp':
                e.preventDefault();
                selectedIndex = (selectedIndex - 1 + items.length) % items.length;
                updateSelection();
                break;
            case 'Enter':
                e.preventDefault();
                if (selectedIndex >= 0 && selectedIndex < items.length) {
                    const username = items[selectedIndex].dataset.username;
                    selectHistoryItem(username);
                }
                break;
            case 'Escape':
                hideDropdownList();
                break;
        }
    };
    
    // 点击外部隐藏下拉列表
    const handleClickOutside = (e) => {
        if (usernameHistoryDropdown && !usernameHistoryDropdown.contains(e.target) && e.target !== loginUsernameInput) {
            hideDropdownList();
        }
    };
    
    // 初始化用户名输入框事件
    const initUsernameInputEvents = () => {
        // 聚焦和点击事件显示下拉列表
        loginUsernameInput.addEventListener('focus', () => {
            if (usernameHistoryManager.getAll().length > 0) {
                showDropdownList();
            }
        });
        
        loginUsernameInput.addEventListener('click', () => {
            if (usernameHistoryManager.getAll().length > 0) {
                showDropdownList();
            }
        });
        
        // 输入事件处理
        loginUsernameInput.addEventListener('input', () => {
            const value = loginUsernameInput.value.trim();
            if (value === '') {
                if (usernameHistoryManager.getAll().length > 0) {
                    showDropdownList();
                } else {
                    hideDropdownList();
                }
            } else {
                // 如果输入的用户名在历史记录中，更新下拉列表
                const history = usernameHistoryManager.getAll();
                const filteredHistory = history.filter(item => 
                    item.username.toLowerCase().includes(value.toLowerCase())
                );
                
                if (filteredHistory.length > 0) {
                    showDropdownList();
                } else {
                    hideDropdownList();
                }
            }
        });
        
        // 键盘事件
        loginUsernameInput.addEventListener('keydown', handleKeyboardNavigation);
        
        // 点击外部隐藏
        document.addEventListener('click', handleClickOutside);
    };
    
    // 初始化事件
    initUsernameInputEvents();
    
    // 选项卡切换功能
    tabButtons.forEach((button, index) => {
        button.addEventListener('click', () => {
            // 隐藏下拉列表
            hideDropdownList();
            
            // 移除所有选项卡的激活状态
            tabButtons.forEach(btn => btn.classList.remove('active'));
            formTabs.forEach(tab => tab.classList.remove('active'));
            
            // 激活当前选项卡
            button.classList.add('active');
            formTabs[index].classList.add('active');
            
            // 重置所有验证消息
            resetValidationMessages();
            
            // 更新提交按钮文本
            submitButtons.forEach(btn => btn.classList.remove('active'));
            submitButtons[index].classList.add('active');
        });
    });
    
    // 登录表单提交验证
    loginForm.addEventListener('submit', function(event) {
        event.preventDefault();
        
        let isValid = true;
        
        // 验证用户名
        const loginUsername = loginUsernameInput.value.trim();
        if (!loginUsername) {
            loginUsernameValidation.textContent = '请输入用户名';
            loginUsernameValidation.style.color = '#dc3545';
            isValid = false;
        } else if (loginUsername.length > 20) {
            loginUsernameValidation.textContent = '用户名长度不能超过20个字符';
            loginUsernameValidation.style.color = '#dc3545';
            isValid = false;
        }
        
        // 验证密码
        const loginPassword = loginPasswordInput.value;
        if (!loginPassword) {
            const passwordValidation = document.createElement('div');
            passwordValidation.className = 'password-validation';
            passwordValidation.textContent = '请输入密码';
            passwordValidation.style.color = '#dc3545';
            loginPasswordInput.parentNode.appendChild(passwordValidation);
            isValid = false;
        }
        
        if (!isValid) {
            return;
        }
        
        // 禁用按钮防止重复提交
        const loginButton = loginForm.querySelector('.submit-button');
        loginButton.disabled = true;
        loginButton.textContent = '登录中...';
        
        // 发送登录请求
        const loginServerUrl = document.getElementById('login-server_url').value;
        fetch('/login', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ username: loginUsername, password: loginPassword, server_url: loginServerUrl })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                // 登录成功，将用户名添加到历史记录
                usernameHistoryManager.add(loginUsername);
                // 跳转到聊天室页面
                window.location.href = '/chat';
            } else {
                // 登录失败，显示错误信息
                loginUsernameValidation.textContent = data.message;
                loginUsernameValidation.style.color = '#dc3545';
                // 恢复按钮状态
                loginButton.disabled = false;
                loginButton.textContent = '登录';
            }
        })
        .catch(error => {
            console.error('登录请求错误:', error);
            loginUsernameValidation.textContent = '登录失败，请稍后重试';
            loginUsernameValidation.style.color = '#dc3545';
            // 恢复按钮状态
            loginButton.disabled = false;
            loginButton.textContent = '登录';
        });
    });
    
    // 注册表单提交验证
    registerForm.addEventListener('submit', function(event) {
        let isValid = true;
        
        // 验证用户名
        const registerUsername = registerUsernameInput.value.trim();
        if (!registerUsername) {
            registerUsernameValidation.textContent = '请输入用户名';
            registerUsernameValidation.style.color = '#dc3545';
            isValid = false;
        } else if (registerUsername.length > 20) {
            registerUsernameValidation.textContent = '用户名长度不能超过20个字符';
            registerUsernameValidation.style.color = '#dc3545';
            isValid = false;
        }
        
        // 验证密码
        const registerPassword = registerPasswordInput.value;
        if (!registerPassword) {
            registerPasswordValidation.textContent = '请输入密码';
            registerPasswordValidation.style.color = '#dc3545';
            isValid = false;
        } else if (registerPassword.length < 6) {
            registerPasswordValidation.textContent = '密码长度不能少于6个字符';
            registerPasswordValidation.style.color = '#dc3545';
            isValid = false;
        }
        
        // 验证确认密码
        const registerConfirmPassword = registerConfirmPasswordInput.value;
        if (!registerConfirmPassword) {
            const confirmPasswordValidation = document.createElement('div');
            confirmPasswordValidation.className = 'confirm-password-validation';
            confirmPasswordValidation.textContent = '请确认密码';
            confirmPasswordValidation.style.color = '#dc3545';
            registerConfirmPasswordInput.parentNode.appendChild(confirmPasswordValidation);
            isValid = false;
        } else if (registerPassword !== registerConfirmPassword) {
            const confirmPasswordValidation = document.createElement('div');
            confirmPasswordValidation.className = 'confirm-password-validation';
            confirmPasswordValidation.textContent = '两次输入的密码不一致';
            confirmPasswordValidation.style.color = '#dc3545';
            registerConfirmPasswordInput.parentNode.appendChild(confirmPasswordValidation);
            isValid = false;
        }
        
        if (!isValid) {
            event.preventDefault();
            return;
        }
        
        // 禁用按钮防止重复提交
        const registerButton = registerForm.querySelector('.submit-button');
        registerButton.disabled = true;
        registerButton.textContent = '注册中...';
    });
    
    // 注册表单的用户名实时验证
    registerUsernameInput.addEventListener('input', debounce(function() {
        const username = registerUsernameInput.value.trim();
        const validationElement = registerUsernameValidation;
        
        if (username.length < 1) {
            validationElement.textContent = '';
            return;
        }
        
        if (username.length > 20) {
            validationElement.textContent = '用户名长度不能超过20个字符';
            validationElement.style.color = '#dc3545';
            return;
        }
        
        // 发送验证请求
        fetch('/validate_username', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ username: username })
        })
        .then(response => response.json())
        .then(data => {
            validationElement.textContent = data.message;
            validationElement.style.color = data.valid ? '#28a745' : '#dc3545';
        })
        .catch(error => {
            console.error('验证用户名时出错:', error);
        });
    }, 300));
    
    // 登录表单的用户名输入框只进行基本验证（长度检查）
    loginUsernameInput.addEventListener('input', debounce(function() {
        const username = loginUsernameInput.value.trim();
        const validationElement = loginUsernameValidation;
        
        if (username.length < 1) {
            validationElement.textContent = '';
            return;
        }
        
        if (username.length > 20) {
            validationElement.textContent = '用户名长度不能超过20个字符';
            validationElement.style.color = '#dc3545';
            return;
        }
        
        // 登录表单不需要检查用户名是否已存在，清空验证消息
        validationElement.textContent = '';
    }, 300));
    
    // 密码验证
    registerPasswordInput.addEventListener('input', function() {
        const password = registerPasswordInput.value;
        if (password.length < 6 && password.length > 0) {
            registerPasswordValidation.textContent = '密码长度不能少于6个字符';
            registerPasswordValidation.style.color = '#dc3545';
        } else {
            registerPasswordValidation.textContent = '';
        }
    });
    
    // 移除了确认密码验证，因为HTML中没有对应的元素
    
    
    // 重置所有验证消息
    function resetValidationMessages() {
        const validationElements = document.querySelectorAll('[id$="-validation"]');
        validationElements.forEach(el => {
            el.textContent = '';
        });
        
        // 移除动态创建的验证消息
        document.querySelectorAll('.password-validation, .confirm-password-validation').forEach(el => {
            el.remove();
        });
    }
    
    // 防抖函数
    function debounce(func, wait) {
        let timeout;
        return function() {
            const context = this;
            const args = arguments;
            clearTimeout(timeout);
            timeout = setTimeout(() => func.apply(context, args), wait);
        };
    }
});